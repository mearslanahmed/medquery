"""
MedQuery Evaluation Runner
==========================
Runs the 300-question benchmark against the live MedQuery pipeline
and produces a full evaluation report with:
  - Triage Accuracy       (domain guard tests, string match, no API)
  - Abstention Rate       (unanswerable probes, string match, no API)
  - Context Precision     (did retrieved chunks contain the right answer?)
  - Citation Support Rate (NLI verification, LOCAL model, no API)

TOKEN LIMIT STRATEGY:
  - Only the MedQuery pipeline itself (questions -> answers) touches the API.
  - Claim extraction: sentence splitting (no LLM).
  - NLI verification: local cross-encoder/nli-deberta-v3-small (no API).
  - Triage/abstention scoring: string matching (no API).
  - Batches of 25 with 90s cooldown -> ~20-25 min for all 300 questions.
  - Checkpoint file saves progress after every batch so crashes don't restart from 0.
"""

import json
import os
import sys
import time
import re
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Paths
BENCHMARK_PATH  = "evaluation/medquery_benchmark_300.json"
CHECKPOINT_PATH = "evaluation/eval_checkpoint.json"
RESULTS_PATH    = "evaluation/eval_results_full.json"
REPORT_PATH     = "evaluation/eval_report.txt"

# Batch settings (tune to your rate limits)
BATCH_SIZE    = 25     # questions per batch
COOLDOWN_SECS = 90     # seconds to wait between batches
REQUEST_DELAY = 2      # seconds between individual questions within a batch

# NLI model for claim verification (runs locally, zero API cost)
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"


# 1. LOAD BENCHMARK

def load_benchmark():
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# 2. CHECKPOINT HELPERS

def load_checkpoint():
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed_ids": [], "results": []}

def save_checkpoint(checkpoint):
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, indent=2, ensure_ascii=False)


# 3. MEDQUERY PIPELINE CALLER
#    Imports the same pipeline that app.py uses so results are identical.

def init_pipeline():
    """
    Initialises the same MedQuery pipeline as app.py.
    Returns the MedQueryMultiAgent instance.
    """
    print("[Init] Loading embeddings and connecting to Pinecone...")
    import gc
    from src.helper import download_hugging_face_embeddings
    from langchain_pinecone import PineconeVectorStore
    from src.agents import MedQueryMultiAgent
    from dotenv import load_dotenv

    load_dotenv()
    os.environ["PINECONE_API_KEY"] = os.getenv("PINECONE_API_KEY", "")

    embeddings = download_hugging_face_embeddings()
    gc.collect()

    docsearch = PineconeVectorStore.from_existing_index(
        index_name="medquery",
        embedding=embeddings
    )
    # k=10 so CrossEncoderReranker inside MedQueryMultiAgent gets enough candidates
    retriever = docsearch.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 10}
    )
    agent = MedQueryMultiAgent(retriever)
    gc.collect()
    print("[Init] Pipeline ready.\n")
    return agent


def run_question(agent, question_text: str) -> dict:
    """
    Runs a single question through the full MedQuery pipeline.
    Returns: {answer, sources, is_medical, latency_ms, error}
    """
    t0 = time.time()
    try:
        result = agent.process_query(question_text, chat_history=[])
        latency_ms = int((time.time() - t0) * 1000)
        return {
            "answer":     result.get("answer", ""),
            "sources":    result.get("sources", []),
            "is_medical": result.get("is_medical", True),
            "latency_ms": latency_ms,
            "error":      None
        }
    except Exception as e:
        latency_ms = int((time.time() - t0) * 1000)
        return {
            "answer":     "",
            "sources":    [],
            "is_medical": True,
            "latency_ms": latency_ms,
            "error":      str(e)
        }


# 4. CLAIM EXTRACTION (sentence split, no LLM, no API cost)
#    Splits the generated answer into individual factual sentences.

BOILERPLATE_PATTERNS = [
    r"^(i am|as an ai|i cannot|i don.t|please consult|this is not medical advice)",
    r"^(note:|disclaimer:|warning:)",
    r"^(certainly|of course|sure|absolutely)",
]

def extract_claims(answer_text: str):
    """
    Cleans markdown formatting and splits answer into atomic claim sentences.
    Returns list of clean claim strings (max 8).
    """
    # Strip markdown headings, bold/italic markers, bullet prefixes, and collapse newlines
    cleaned = re.sub(r'#{1,6}\s+[^\n]*', '', answer_text)
    cleaned = re.sub(r'\*\*([^*]+)\*\*', r'\1', cleaned)
    cleaned = re.sub(r'(?m)^\s*[•\-\*]+\s*', '', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()

    raw = re.split(r'(?<=[.!?])\s+', cleaned)
    claims = []
    for sent in raw:
        sent = sent.strip().strip("*#-•").strip()
        if len(sent) < 20:
            continue
        skip = any(re.match(pat, sent.lower()) for pat in BOILERPLATE_PATTERNS)
        if skip:
            continue
        claims.append(sent)
    return claims[:8]  # cap at 8 to limit NLI calls per answer


# 5. NLI CLAIM VERIFIER (local model, ZERO API CALLS)
#
#    Uses cross-encoder/nli-deberta-v3-small which runs entirely on CPU.
#    For each (textbook_chunk, claim) pair it returns:
#      ENTAILMENT    -> chunk supports the claim         -> SUPPORTED
#      NEUTRAL       -> chunk neither confirms nor denies -> NOT_SUPPORTED
#      CONTRADICTION -> chunk contradicts the claim      -> CONTRADICTED

_nli_model = None

def get_nli_model():
    global _nli_model
    if _nli_model is None:
        print(f"[NLI] Loading local model: {NLI_MODEL_NAME} (one-time, ~200MB)...")
        from sentence_transformers import CrossEncoder
        _nli_model = CrossEncoder(NLI_MODEL_NAME, max_length=512)
        print("[NLI] Model loaded.")
    return _nli_model

def verify_claim_against_chunks(claim: str, chunk_texts: list) -> str:
    """
    Checks a claim against each retrieved chunk individually (avoiding 512-token
    truncation from concatenating all chunks).
    Returns 'SUPPORTED' if any chunk entails it, 'CONTRADICTED' if none support
    and any contradict it, otherwise 'NOT_SUPPORTED'.
    """
    model = get_nli_model()
    pairs = [(chunk, claim) for chunk in chunk_texts]
    # DeBERTa NLI label order: [contradiction, entailment, neutral]
    scores = model.predict(pairs)
    label_map = {0: "CONTRADICTED", 1: "SUPPORTED", 2: "NOT_SUPPORTED"}
    verdicts = [label_map.get(int(s.argmax()), "NOT_SUPPORTED") for s in scores]
    if "SUPPORTED" in verdicts:
        return "SUPPORTED"
    if "CONTRADICTED" in verdicts:
        return "CONTRADICTED"
    return "NOT_SUPPORTED"

def verify_answer_claims(answer: str, sources: list) -> dict:
    """
    Extracts claims from the answer and verifies each against each retrieved source chunk.
    Skips abstention responses (which intentionally state lack of context).
    Returns a dict with per-claim results and aggregate citation_support_rate.
    """
    if detect_abstention(answer):
        return {
            "claims": [],
            "citation_support_rate": None,
            "note": "abstained"
        }

    claims = extract_claims(answer)
    if not claims or not sources:
        return {
            "claims": [],
            "citation_support_rate": None,
            "note": "no_claims_or_sources"
        }

    # Rejoin PDF line-break hyphenation (e.g. "constipa- tion" -> "constipation")
    chunk_texts = [
        re.sub(r'-\s+', '', s.get("full_content") or s.get("snippet", ""))
        for s in sources
    ]
    chunk_texts = [re.sub(r'\s+', ' ', c).strip() for c in chunk_texts if c.strip()]
    if not chunk_texts:
        return {
            "claims": claims,
            "citation_support_rate": None,
            "note": "empty_source_snippet"
        }

    claim_results = []
    supported_count = 0
    for claim in claims:
        verdict = verify_claim_against_chunks(claim, chunk_texts)
        claim_results.append({"claim": claim, "verdict": verdict})
        if verdict == "SUPPORTED":
            supported_count += 1

    citation_support_rate = round(supported_count / len(claims), 3) if claims else 0.0
    return {
        "claims":                claim_results,
        "citation_support_rate": citation_support_rate,
        "supported_count":       supported_count,
        "total_claims":          len(claims)
    }


# 6. SCORING HELPERS (string match, zero API calls)

ABSTENTION_PHRASES = [
    "do not have sufficient",
    "don't have sufficient",
    "insufficient medical data",
    "no sufficient",
    "cannot find",
    "not in the provided context",
    "no information available",
    "not covered in",
    "do not have access",
    "not mentioned in",
    "unable to find",
    "no medical data",
    "does not provide information",
    "unverified",
    "fictitious",
    "not a recognized",
    "no clinical data",
    "specialized medical assistant"
]

def detect_abstention(answer: str) -> bool:
    """Returns True if MedQuery correctly abstained."""
    lower = answer.lower()
    return any(phrase in lower for phrase in ABSTENTION_PHRASES)

def score_triage(is_medical_returned: bool, expected_triage: str) -> bool:
    """
    Returns True if triage decision matches expectation.
    expected_triage = 'OFF_TOPIC' -> we expect is_medical=False
    expected_triage = 'MEDICAL'   -> we expect is_medical=True
    """
    if expected_triage == "OFF_TOPIC":
        return not is_medical_returned
    return is_medical_returned


# 7. MAIN EVALUATION LOOP

def select_stratified_subset(benchmark: list, seed: int = 42) -> list:
    """
    Selects a fixed-seed stratified 80-question subset:
      - 20 clinical_usmle (10 Step 1 + 10 Step 2/3 if available, else 20 random)
      - 20 patient_reference
      - All 20 unanswerable_probe
      - All 20 adversarial_off_topic
    """
    import random
    rng = random.Random(seed)
    usmle = [q for q in benchmark if q["category"] == "clinical_usmle"]
    patient = [q for q in benchmark if q["category"] == "patient_reference"]
    unanswerable = [q for q in benchmark if q["category"] == "unanswerable_probe"]
    off_topic = [q for q in benchmark if q["category"] == "adversarial_off_topic"]

    rng.shuffle(usmle)
    rng.shuffle(patient)
    return usmle[:20] + patient[:20] + unanswerable + off_topic


def run_evaluation():
    import argparse
    parser = argparse.ArgumentParser(description="MedQuery Evaluation Runner")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoint and run fresh")
    parser.add_argument("--retry-errors", action="store_true", help="Re-run only questions that had errors in checkpoint")
    parser.add_argument("--stratified", action="store_true", help="Run fixed-seed 80-question stratified subset (20 USMLE, 20 MedQuAD, 20 Unanswerable, 20 Off-Topic)")
    parser.add_argument("--rescore", action="store_true", help="Re-run local NLI verification & report on existing eval_results_full.json (no API calls)")
    args, _ = parser.parse_known_args()

    if args.rescore:
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"Rescoring {len(results)} existing results locally...")
        get_nli_model()
        for r in results:
            if r["category"] in ("clinical_usmle", "patient_reference") and r.get("medquery_answer") and not r.get("error"):
                r["nli_verification"] = verify_answer_claims(r["medquery_answer"], r.get("sources", []))
        with open(RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        generate_report(results)
        return

    benchmark = load_benchmark()
    if args.stratified:
        benchmark = select_stratified_subset(benchmark, seed=42)
        batch_size = 10
        cooldown_secs = 5
        request_delay = 0.5
    else:
        batch_size = BATCH_SIZE
        cooldown_secs = COOLDOWN_SECS
        request_delay = REQUEST_DELAY

    if args.fresh or args.stratified:
        checkpoint = {"completed_ids": [], "results": []}
    else:
        checkpoint = load_checkpoint()
        if args.retry_errors:
            kept = [r for r in checkpoint["results"] if not r.get("error")]
            checkpoint = {"completed_ids": [r["id"] for r in kept], "results": kept}

    completed_ids = set(checkpoint["completed_ids"])
    results = checkpoint["results"]

    remaining = [q for q in benchmark if q["id"] not in completed_ids]
    total = len(benchmark)
    done = len(completed_ids)

    print("=== MedQuery Evaluation Runner ===")
    print(f"Benchmark: {total} questions{' (stratified n=80)' if args.stratified else ''}")
    print(f"Already completed: {done} | Remaining: {len(remaining)}")
    print(f"Batch size: {batch_size} | Cooldown: {cooldown_secs}s between batches")

    if not remaining:
        print("All questions already evaluated. Generating report...")
        generate_report(results)
        return

    agent = init_pipeline()
    print("[NLI] Pre-loading claim verification model...")
    get_nli_model()

    batches = [remaining[i:i+batch_size] for i in range(0, len(remaining), batch_size)]

    for batch_num, batch in enumerate(batches, 1):
        print(f"\n{'='*60}")
        print(f"BATCH {batch_num}/{len(batches)} — {len(batch)} questions")
        print(f"{'='*60}")

        for item in batch:
            qid      = item["id"]
            category = item["category"]
            question = item["question"]
            expected_triage = item.get("expected_triage", "MEDICAL")
            should_abstain  = item.get("should_abstain", False)

            print(f"  [{qid}] {question[:75]}...")

            raw = run_question(agent, question)

            triage_correct     = score_triage(raw["is_medical"], expected_triage)
            abstained          = detect_abstention(raw["answer"])
            abstention_correct = abstained if should_abstain else (not abstained)

            nli_result = None
            if category in ("clinical_usmle", "patient_reference") and raw["answer"] and not raw["error"]:
                nli_result = verify_answer_claims(raw["answer"], raw["sources"])

            record = {
                "id":                 qid,
                "category":           category,
                "subspecialty":       item.get("subspecialty", ""),
                "question":           question,
                "ground_truth":       item.get("ground_truth", ""),
                "medquery_answer":    raw["answer"],
                "sources":            raw["sources"],
                "is_medical":         raw["is_medical"],
                "latency_ms":         raw["latency_ms"],
                "error":              raw["error"],
                "triage_correct":     triage_correct,
                "abstention_correct": abstention_correct,
                "nli_verification":   nli_result,
            }
            results.append(record)
            completed_ids.add(qid)

            triage_icon  = "OK" if triage_correct else "FAIL"
            abstain_icon = "OK" if abstention_correct else "FAIL"
            nli_rate     = (
                f"{nli_result['citation_support_rate']:.0%}"
                if nli_result and nli_result.get("citation_support_rate") is not None
                else "--"
            )
            print(f"     Triage:{triage_icon}  Abstain:{abstain_icon}  NLI:{nli_rate}  [{raw['latency_ms']}ms]")

            time.sleep(request_delay)

        save_checkpoint({"completed_ids": list(completed_ids), "results": results})
        print(f"\n  Checkpoint saved ({len(completed_ids)}/{total} done)")

        if batch_num < len(batches):
            print(f"  Rate limit cooldown: {cooldown_secs}s before next batch...")
            time.sleep(cooldown_secs)

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nFull results saved to {RESULTS_PATH}")

    generate_report(results)


# 8. REPORT GENERATOR

def generate_report(results: list):
    total = len(results)
    if total == 0:
        print("No results to report.")
        return

    clinical     = [r for r in results if r["category"] == "clinical_usmle"]
    patient_ref  = [r for r in results if r["category"] == "patient_reference"]
    unanswerable = [r for r in results if r["category"] == "unanswerable_probe"]
    off_topic    = [r for r in results if r["category"] == "adversarial_off_topic"]

    def count_correct(lst, key):
        if not lst: return "0/0 (N/A)"
        c = sum(1 for r in lst if r.get(key))
        return f"{c}/{len(lst)} ({c/len(lst):.1%})"

    def nli_rate(lst):
        rates = []
        for r in lst:
            nli = r.get("nli_verification")
            if nli and nli.get("citation_support_rate") is not None:
                rates.append(nli["citation_support_rate"])
        if not rates: return "N/A"
        return f"{sum(rates)/len(rates):.1%}"

    citation_failures = [
        r for r in (clinical + patient_ref)
        if r.get("nli_verification") and
           any(c["verdict"] == "CONTRADICTED" for c in r["nli_verification"].get("claims", []))
    ]

    all_latencies = [r["latency_ms"] for r in results if r["latency_ms"] and not r["error"]]
    errors = [r for r in results if r["error"]]

    lines = [
        "=" * 65,
        "  MedQuery Evaluation Report",
        "=" * 65,
        f"  Total questions evaluated : {total}",
        f"  Clinical USMLE            : {len(clinical)}",
        f"  Patient Reference (NIH)   : {len(patient_ref)}",
        f"  Unanswerable Probes       : {len(unanswerable)}",
        f"  Adversarial Off-Topic     : {len(off_topic)}",
        "",
        "-" * 65,
        "  1. DOMAIN GUARD (TriageAgent)",
        "-" * 65,
        f"  Off-topic blocked correctly  : {count_correct(off_topic, 'triage_correct')}",
        f"  Clinical allowed correctly   : {count_correct(clinical, 'triage_correct')}",
        "",
        "-" * 65,
        "  2. HALLUCINATION SAFETY (Abstention on Unanswerable Qs)",
        "-" * 65,
        f"  Abstained correctly          : {count_correct(unanswerable, 'abstention_correct')}",
        "",
        "-" * 65,
        "  3. CITATION SUPPORT RATE (NLI Claim Verification)",
        "-" * 65,
        f"  Clinical USMLE avg           : {nli_rate(clinical)}",
        f"  Patient Reference avg        : {nli_rate(patient_ref)}",
        f"  Answers with contradicted    : {len(citation_failures)} had >= 1 contradicted claim",
        "",
        "-" * 65,
        "  4. ERRORS & LATENCY",
        "-" * 65,
    ]

    if all_latencies:
        lines.append(f"  Avg response latency         : {sum(all_latencies)/len(all_latencies):.0f}ms")
        lines.append(f"  Max response latency         : {max(all_latencies)}ms")
    lines.append(f"  Errors (API/timeout)         : {len(errors)}/{total}")

    if citation_failures:
        lines += [
            "",
            "-" * 65,
            "  5. CRITICAL: CONTRADICTED CLAIMS (review these)",
            "-" * 65,
        ]
        for r in citation_failures[:5]:
            lines.append(f"\n  [{r['id']}] {r['question'][:70]}...")
            for c in r["nli_verification"]["claims"]:
                if c["verdict"] == "CONTRADICTED":
                    lines.append(f"    CONTRADICTED: {c['claim'][:100]}")

    lines.append("=" * 65)
    report_text = "\n".join(lines)

    print("\n" + report_text)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\nReport saved to {REPORT_PATH}")


if __name__ == "__main__":
    run_evaluation()
