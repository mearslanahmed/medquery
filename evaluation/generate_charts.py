"""
MedQuery Evaluation — Chart Generator
======================================
Reads evaluation/eval_results_full.json and produces 5 publication-quality
standard white-theme charts saved to evaluation/charts/:

  1. overall_scores.png      - 4-metric horizontal bar chart (headline graphic)
  2. category_breakdown.png  - NLI citation support by category
  3. nli_verdict_pie.png     - Claim verdict distribution pie
  4. latency_histogram.png   - Response latency distribution
  5. triage_accuracy.png     - Stacked bar: correct vs incorrect per category

Run after evaluation is complete:
  python evaluation/generate_charts.py
"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

RESULTS_PATH = "evaluation/eval_results_full.json"
CHARTS_DIR   = "evaluation/charts"

# Professional color palette (accessible, publication-ready)
BLUE    = "#2563EB"
GREEN   = "#16A34A"
ORANGE  = "#EA580C"
RED     = "#DC2626"
PURPLE  = "#7C3AED"
TEAL    = "#0891B2"
GRAY    = "#6B7280"
LIGHT   = "#F3F4F6"


def load_results():
    if not os.path.exists(RESULTS_PATH):
        print(f"ERROR: {RESULTS_PATH} not found. Run run_eval.py first.")
        sys.exit(1)
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_style(plt, mpl):
    """Apply clean, professional white style — standard ML paper aesthetic."""
    mpl.rcParams.update({
        # Font
        "font.family":         "DejaVu Sans",
        "font.size":           11,
        "axes.titlesize":      13,
        "axes.titleweight":    "bold",
        "axes.titlepad":       12,
        "axes.labelsize":      11,
        "axes.labelcolor":     "#111827",
        "axes.labelweight":    "normal",
        # Tick
        "xtick.color":         "#374151",
        "ytick.color":         "#374151",
        "xtick.labelsize":     10,
        "ytick.labelsize":     10,
        "xtick.direction":     "out",
        "ytick.direction":     "out",
        # Grid
        "axes.grid":           True,
        "grid.color":          "#E5E7EB",
        "grid.linestyle":      "-",
        "grid.linewidth":      0.8,
        "grid.alpha":          1.0,
        # Axes
        "axes.facecolor":      "#FFFFFF",
        "axes.edgecolor":      "#D1D5DB",
        "axes.linewidth":      0.8,
        "axes.spines.top":     False,
        "axes.spines.right":   False,
        # Figure
        "figure.facecolor":    "#FFFFFF",
        "figure.dpi":          150,
        "figure.edgecolor":    "#FFFFFF",
        # Legend
        "legend.facecolor":    "#FFFFFF",
        "legend.edgecolor":    "#D1D5DB",
        "legend.fontsize":     10,
        "legend.framealpha":   1.0,
        # Text
        "text.color":          "#111827",
        # Savefig
        "savefig.facecolor":   "#FFFFFF",
        "savefig.edgecolor":   "#FFFFFF",
        "savefig.bbox":        "tight",
        "savefig.pad_inches":  0.15,
    })


# CHART 1: Overall Scores (Headline Graphic)

def chart_overall_scores(results, plt):
    clinical     = [r for r in results if r["category"] == "clinical_usmle"]
    patient_ref  = [r for r in results if r["category"] == "patient_reference"]
    unanswerable = [r for r in results if r["category"] == "unanswerable_probe"]
    off_topic    = [r for r in results if r["category"] == "adversarial_off_topic"]

    triage_pct = (
        sum(1 for r in off_topic if r.get("triage_correct")) / len(off_topic) * 100
        if off_topic else 0
    )
    abst_pct = (
        sum(1 for r in unanswerable if r.get("abstention_correct")) / len(unanswerable) * 100
        if unanswerable else 0
    )
    clinical_pct = (
        sum(1 for r in clinical if r.get("triage_correct")) / len(clinical) * 100
        if clinical else 0
    )
    nli_rates = [
        r["nli_verification"]["citation_support_rate"]
        for r in (clinical + patient_ref)
        if r.get("nli_verification") and r["nli_verification"].get("citation_support_rate") is not None
    ]
    nli_pct = (sum(nli_rates) / len(nli_rates) * 100) if nli_rates else 0

    metrics = [
        "Citation Support Rate\n(NLI Verified, Local Model)",
        "Clinical Domain Allowance\n(Triage — Medical Qs Passed)",
        "Hallucination Safety\n(Unanswerable Qs Abstained)",
        "Domain Guard Accuracy\n(Off-Topic Qs Blocked)",
    ]
    values  = [nli_pct, clinical_pct, abst_pct, triage_pct]
    colors  = [PURPLE, TEAL, GREEN, BLUE]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    bars = ax.barh(metrics, values, color=colors, height=0.52,
                   edgecolor="white", linewidth=0)

    for bar, val in zip(bars, values):
        ax.text(
            val + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center", ha="left",
            fontsize=11, fontweight="bold", color="#111827"
        )

    ax.set_xlim(0, 112)
    ax.set_xlabel("Score (%)", labelpad=8)
    ax.set_title("MedQuery — RAG Evaluation Results", pad=14)
    ax.axvline(x=80, color="#9CA3AF", linewidth=1.0, linestyle="--", zorder=0)
    ax.text(80.8, -0.55, "80% baseline", color="#9CA3AF", fontsize=8.5)
    ax.set_axisbelow(True)

    # Subtle alternating row shading
    for i in range(len(metrics)):
        if i % 2 == 0:
            ax.axhspan(i - 0.35, i + 0.35, color="#F9FAFB", zorder=0)

    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, "overall_scores.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── CHART 2: NLI Citation Support Rate by Category ──────────────────────────

def chart_category_breakdown(results, plt):
    categories = {
        "Clinical\n(USMLE)":         [r for r in results if r["category"] == "clinical_usmle"],
        "Patient Reference\n(NIH)":  [r for r in results if r["category"] == "patient_reference"],
    }

    labels, means, counts, stderrs = [], [], [], []
    import math
    for label, group in categories.items():
        rates = [
            r["nli_verification"]["citation_support_rate"] * 100
            for r in group
            if r.get("nli_verification") and r["nli_verification"].get("citation_support_rate") is not None
        ]
        if rates:
            avg = sum(rates) / len(rates)
            variance = sum((x - avg) ** 2 for x in rates) / len(rates)
            labels.append(label)
            means.append(avg)
            counts.append(len(rates))
            stderrs.append(math.sqrt(variance / len(rates)))

    if not labels:
        print("  Skipping category_breakdown (no NLI data yet)")
        return

    colors = [BLUE, TEAL]
    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.bar(
        labels, means,
        color=colors[:len(labels)],
        width=0.4,
        edgecolor="white",
        linewidth=0,
        yerr=stderrs,
        capsize=5,
        error_kw={"elinewidth": 1.5, "ecolor": "#374151", "capthick": 1.5}
    )

    for bar, val, n in zip(bars, means, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(stderrs) + 1.5,
            f"{val:.1f}%\n(n={n})",
            ha="center", fontsize=10.5, fontweight="bold", color="#111827"
        )

    ax.set_ylim(0, 115)
    ax.set_ylabel("Citation Support Rate (%)")
    ax.set_title("Citation Support Rate by Category\n(NLI Verified — Local Model, No API Cost)")
    ax.axhline(y=80, color="#9CA3AF", linewidth=1.0, linestyle="--", zorder=0)
    ax.text(1.25, 81.5, "80%\nbaseline", color="#9CA3AF", fontsize=8.5, va="bottom")
    ax.set_axisbelow(True)

    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, "category_breakdown.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── CHART 3: NLI Verdict Breakdown Pie ──────────────────────────────────────

def chart_nli_pie(results, plt):
    supported = not_supported = contradicted = 0
    for r in results:
        nli = r.get("nli_verification")
        if not nli:
            continue
        for claim in nli.get("claims", []):
            v = claim.get("verdict", "")
            if v == "SUPPORTED":
                supported += 1
            elif v == "CONTRADICTED":
                contradicted += 1
            else:
                not_supported += 1

    total_claims = supported + not_supported + contradicted
    if total_claims == 0:
        print("  Skipping nli_verdict_pie (no claim data yet)")
        return

    labels = ["Supported", "Not Supported", "Contradicted"]
    sizes  = [supported, not_supported, contradicted]
    colors = [GREEN, ORANGE, RED]
    explode = (0.03, 0.0, 0.06)

    fig, ax = plt.subplots(figsize=(7, 5.5))

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=None,
        colors=colors,
        explode=explode,
        autopct="%1.1f%%",
        startangle=130,
        textprops={"fontsize": 11, "color": "#111827"},
        wedgeprops={"edgecolor": "white", "linewidth": 2.5},
        pctdistance=0.78
    )
    for at in autotexts:
        at.set_fontsize(10.5)
        at.set_fontweight("bold")
        at.set_color("white")

    # Custom legend with counts
    legend_labels = [
        f"Supported  ({supported:,})",
        f"Not Supported  ({not_supported:,})",
        f"Contradicted  ({contradicted:,})",
    ]
    ax.legend(
        wedges, legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=1,
        frameon=True,
        fontsize=10
    )
    ax.set_title(
        f"NLI Claim Verification — {total_claims:,} Atomic Claims\n"
        f"(cross-encoder/nli-deberta-v3-small, CPU Only)",
        pad=12
    )

    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, "nli_verdict_pie.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── CHART 4: Latency Histogram ──────────────────────────────────────────────

def chart_latency(results, plt):
    latencies = [r["latency_ms"] for r in results if r.get("latency_ms") and not r.get("error")]
    if not latencies:
        print("  Skipping latency_histogram (no latency data yet)")
        return

    fig, ax = plt.subplots(figsize=(9, 5))

    n, bins, patches = ax.hist(
        latencies, bins=30,
        color=BLUE, edgecolor="white", linewidth=0.6,
        alpha=0.88
    )

    # Colour bars by performance zone
    for patch, left in zip(patches, bins[:-1]):
        if left < 3000:
            patch.set_facecolor(GREEN)
        elif left < 6000:
            patch.set_facecolor(ORANGE)
        else:
            patch.set_facecolor(RED)

    avg = sum(latencies) / len(latencies)
    p95 = sorted(latencies)[int(len(latencies) * 0.95)]

    ax.axvline(avg, color="#374151", linewidth=1.4, linestyle="--")
    ax.axvline(p95, color=ORANGE,    linewidth=1.4, linestyle=":")
    ax.text(avg + 120, ax.get_ylim()[1] * 0.92,
            f"Mean\n{avg/1000:.1f}s", fontsize=9, color="#374151", va="top")
    ax.text(p95 + 120, ax.get_ylim()[1] * 0.72,
            f"p95\n{p95/1000:.1f}s", fontsize=9, color=ORANGE, va="top")

    # Zone legend
    from matplotlib.patches import Patch
    legend_els = [
        Patch(facecolor=GREEN,  label="< 3s  (Fast)"),
        Patch(facecolor=ORANGE, label="3–6s  (Acceptable)"),
        Patch(facecolor=RED,    label="> 6s  (Slow)"),
    ]
    ax.legend(handles=legend_els, loc="upper right", frameon=True)

    ax.set_xlabel("Response Latency (ms)")
    ax.set_ylabel("Number of Queries")
    ax.set_title("MedQuery Response Latency Distribution\n(End-to-End: Triage → Retrieval → Rerank → LLM → Citations)")
    ax.set_axisbelow(True)

    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, "latency_histogram.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── CHART 5: Triage & Abstention Accuracy Stacked Bar ───────────────────────

def chart_triage(results, plt):
    categories = [
        ("Clinical\n(USMLE)",          "clinical_usmle",       "triage_correct"),
        ("Patient\nReference",          "patient_reference",    "triage_correct"),
        ("Unanswerable\nProbes",        "unanswerable_probe",   "abstention_correct"),
        ("Off-Topic\n(Domain Guard)",   "adversarial_off_topic","triage_correct"),
    ]

    labels, corrects, incorrects = [], [], []
    for label, cat, key in categories:
        group = [r for r in results if r["category"] == cat]
        if not group:
            continue
        c = sum(1 for r in group if r.get(key))
        labels.append(label)
        corrects.append(c)
        incorrects.append(len(group) - c)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))

    x = list(range(len(labels)))
    totals = [c + i for c, i in zip(corrects, incorrects)]

    bar1 = ax.bar(x, corrects,   color=GREEN,  label="Correct",
                  edgecolor="white", linewidth=0.5)
    ax.bar(x, incorrects, color=RED,    label="Incorrect",
           bottom=corrects, edgecolor="white", linewidth=0.5)

    # Percentage labels above each bar
    for xi, c, tot in zip(x, corrects, totals):
        pct = c / tot * 100 if tot else 0
        ax.text(xi, tot + 0.4, f"{pct:.0f}%",
                ha="center", fontsize=11, fontweight="bold", color="#111827")
        ax.text(xi, c / 2, str(c),
                ha="center", va="center", fontsize=9.5,
                color="white", fontweight="bold")
        if tot - c > 0:
            ax.text(xi, c + (tot - c) / 2, str(tot - c),
                    ha="center", va="center", fontsize=9.5,
                    color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of Questions")
    ax.set_title("Triage & Abstention Accuracy by Category\n(Numbers inside bars = question count)")
    ax.legend(loc="upper right", frameon=True)
    ax.set_ylim(0, max(totals) * 1.12)
    ax.set_axisbelow(True)

    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, "triage_accuracy.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    results = load_results()
    os.makedirs(CHARTS_DIR, exist_ok=True)

    try:
        import matplotlib
        import matplotlib as mpl
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("ERROR: matplotlib not installed.")
        print("Install: myenv\\Scripts\\pip.exe install matplotlib")
        sys.exit(1)

    setup_style(plt, mpl)

    print(f"Generating charts from {len(results)} evaluation results...\n")
    chart_overall_scores(results, plt)
    chart_category_breakdown(results, plt)
    chart_nli_pie(results, plt)
    chart_latency(results, plt)
    chart_triage(results, plt)

    print(f"\nAll charts saved to: {CHARTS_DIR}/")
    for fname in sorted(os.listdir(CHARTS_DIR)):
        if fname.endswith(".png"):
            size_kb = os.path.getsize(os.path.join(CHARTS_DIR, fname)) // 1024
            print(f"  {fname}  ({size_kb} KB)")


if __name__ == "__main__":
    main()
