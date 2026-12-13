"""The six required charts, drawn from the evaluation result JSON files.

One palette (seaborn "Set2") and one style across all charts; titles, axis
labels, legends, grid lines and annotated targets on every chart."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

PALETTE = sns.color_palette("Set2", 8)
MODE_COLORS = {"semantic": PALETTE[0], "keyword": PALETTE[1], "hybrid": PALETTE[2]}
PASS, FAIL = PALETTE[0], PALETTE[1]


def _style():
    sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=1.05)
    plt.rcParams.update({"axes.titleweight": "bold", "axes.titlesize": 13, "figure.dpi": 110,
                         "savefig.bbox": "tight", "savefig.dpi": 150})


def _load(results: Path, name: str):
    p = results / name
    return json.loads(p.read_text()) if p.exists() else None


def retrieval_comparison(data: dict, out: Path) -> Path:
    modes = [m for m in ("semantic", "keyword", "hybrid") if m in data["modes"]]
    metrics = [("recall@5", "Recall@5"), ("precision@5", "Precision@5"), ("mrr", "MRR")]
    fig, ax = plt.subplots(figsize=(9, 5))
    w = 0.26
    x = np.arange(len(metrics))
    for i, m in enumerate(modes):
        vals = [data["modes"][m][k] for k, _ in metrics]
        label = f"{m.capitalize()}" + (f" (α={data.get('alpha', 0.7)})" if m == "hybrid" else "")
        bars = ax.bar(x + (i - 1) * w, vals, w, label=label, color=MODE_COLORS[m], edgecolor="white")
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
    ax.axhline(0.80, ls="--", color="#555", lw=1)
    ax.text(-0.45, 0.81, "Recall@5 target 0.80", ha="left", va="bottom", fontsize=9, color="#333",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    ax.set_xticks(x, [lbl for _, lbl in metrics])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_xlabel("Metric")
    n = data.get("n_queries")
    ax.set_title(f"Retrieval performance by search mode ({n} labelled queries)")
    ax.legend(title="Search mode", loc="upper right", ncols=3)
    ax.set_ylim(0, 1.15)
    p = out / "01_retrieval_performance.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def latency_distribution(data: dict, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in ("keyword", "semantic", "hybrid"):
        lat = np.asarray(data["modes"].get(m, {}).get("latencies_ms", []), dtype=float) / 1000
        if lat.size:
            sns.histplot(lat, ax=ax, kde=True, bins=25, color=MODE_COLORS[m], alpha=0.45,
                         label=f"{m.capitalize()} (p95 {np.percentile(lat, 95) * 1000:.0f} ms)", stat="count")
    ax.axvline(2.0, color="#c0392b", ls="--", lw=1.5)
    ax.text(2.0, ax.get_ylim()[1] * 0.92, "  2 s target", color="#c0392b", fontsize=10, va="top")
    ax.set_xscale("log")
    ax.set_xlabel("Search latency (seconds, log scale)")
    ax.set_ylabel("Number of queries")
    ax.set_title("Query latency distribution by search mode")
    ax.legend(title="Search mode")
    p = out / "02_query_latency.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def suggestion_acceptance(data: dict, out: Path) -> Path:
    rows = data["types"]
    order = ["summary", "components", "story_points", "priority", "assignee"]
    labels = {"summary": "Summary improvement", "components": "Component recommendation",
              "story_points": "Story points (within ±2)", "priority": "Priority analysis",
              "assignee": "Assignee suggestion"}
    names, vals, targets, colors = [], [], [], []
    for t in order:
        r = rows[t]
        names.append(labels[t])
        vals.append(r["acceptance_rate"])
        targets.append(r["target_rate"])
        colors.append(PASS if r["acceptance_rate"] > r["target_rate"] else FAIL)   # targets are strict (">")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(names))
    bars = ax.barh(y, vals, color=colors, edgecolor="white")
    for i, (v, t) in enumerate(zip(vals, targets)):
        ax.plot([t, t], [i - 0.4, i + 0.4], color="#333", lw=2)
        inside = v > 0.88
        ax.text(v - 0.01 if inside else v + 0.01, i, f"{v:.1%}", va="center", ha="right" if inside else "left",
                fontsize=10, fontweight="bold", color="white" if inside else "#222")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Acceptance rate (accepted by judge / matches historical decision)")
    ax.set_title("Suggestion acceptance by type")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PASS, label="Target met"), Patch(color=FAIL, label="Target missed"),
                       Line2D([0], [0], color="#333", lw=2, label="Target")], loc="lower right")
    p = out / "03_suggestion_acceptance.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def velocity_tracking(data: dict, out: Path) -> Path:
    projects = list(data["projects"].items())
    fig, axes = plt.subplots(len(projects), 1, figsize=(11, 4.2 * len(projects)), squeeze=False)
    for ax, (proj, d) in zip(axes[:, 0], projects):
        sp = d["sprints"]
        x = np.arange(len(sp))
        actual = np.array([s["actual"] for s in sp], dtype=float)
        pred = np.array([s["predicted"] for s in sp], dtype=float)
        ax.fill_between(x, pred * 0.85, pred * 1.15, color=PALETTE[2], alpha=0.25, label="±15% band around prediction")
        ax.plot(x, pred, "o--", color=PALETTE[2], label="Predicted velocity", lw=2)
        ax.plot(x, actual, "o-", color=PALETTE[1], label="Actual velocity", lw=2)
        for i, s in enumerate(sp):
            if abs(s["error_pct"]) > 15:
                ax.annotate(f"{s['error_pct']:+.0f}%", (i, actual[i]), textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=8, color="#c0392b")
        labels = [s["name"] if len(s["name"]) <= 12 else str(s.get("start", s["name"]))[:10] for s in sp]
        ax.set_xticks(x, labels, rotation=40, ha="right", fontsize=8)
        ax.set_ylim(0, max(actual.max(), (pred * 1.15).max()) * 1.18)
        ax.set_xlabel("Sprint (name, or start date for long names; chronological walk-forward test)")
        ax.set_ylabel("Completed story points")
        ax.set_title(f"{proj}: actual vs predicted velocity (MAPE {d['mape']:.1f}%, median {d['median_ape']:.1f}%, "
                     f"{d['within_15pct']:.0%} of sprints within ±15%)")
        ax.legend(loc="best", fontsize=9)
    fig.suptitle(f"Sprint velocity tracking (recency-weighted mean of last {data['lookback']} sprints)",
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    p = out / "04_sprint_velocity.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def agent_timeline(data: dict, out: Path) -> Path:
    runs = data["runs"]
    agents = ["Retrieval", "Context", "Suggestion", "Sprint Planner", "Documentation"]
    colors = {a: PALETTE[i] for i, a in enumerate(agents)}
    fig, ax = plt.subplots(figsize=(11, 1.2 + 0.9 * len(runs)))
    for r_i, run in enumerate(runs):
        for step in run["steps"]:
            ax.barh(r_i, step["end"] - step["start"], left=step["start"], height=0.55,
                    color=colors.get(step["agent"], PALETTE[7]), edgecolor="white")
            if step["end"] - step["start"] > run["total"] * 0.06:
                ax.text(step["start"] + (step["end"] - step["start"]) / 2, r_i, f"{step['end'] - step['start']:.1f}s",
                        ha="center", va="center", fontsize=8)
    ax.set_yticks(range(len(runs)), [r["label"] for r in runs], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Elapsed time (seconds)")
    ax.set_ylabel("Query")
    ax.set_title("Agent execution timeline (CrewAI, sequential process; output of each agent feeds the next)")
    from matplotlib.patches import Patch
    used = {s["agent"] for r in runs for s in r["steps"]}
    ax.legend(handles=[Patch(color=colors[a], label=a) for a in agents if a in used], title="Agent",
              loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    p = out / "05_agent_timeline.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def similarity_distribution(data: dict, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    rel = np.asarray(data["cosines"]["relevant"], dtype=float)
    non = np.asarray(data["cosines"]["non_relevant"], dtype=float)
    bins = np.linspace(min(rel.min(initial=1), non.min(initial=1), 0.2), 1.0, 30)
    ax.hist(non, bins=bins, alpha=0.6, color=PALETTE[1], label=f"Non-relevant results (n={non.size})")
    ax.hist(rel, bins=bins, alpha=0.7, color=PALETTE[0], label=f"Relevant results (n={rel.size})")
    ax.axvline(0.75, color="#c0392b", ls="--", lw=1.5)
    above = (rel >= 0.75).mean() if rel.size else 0
    ax.text(0.752, ax.get_ylim()[1] * 0.92, f" threshold 0.75\n {above:.0%} of relevant ≥ 0.75", color="#c0392b",
            fontsize=9, va="top")
    ax.set_xlabel("Cosine similarity (query ↔ issue embedding, text-embedding-3-small)")
    ax.set_ylabel("Number of top-5 hybrid results")
    ax.set_title("Similarity score distribution of hybrid search results")
    ax.legend(loc="upper left")
    p = out / "06_similarity_distribution.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def render_all(results: Path, out: Path) -> list[Path]:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    made = []
    if (d := _load(results, "retrieval_eval.json")):
        made += [retrieval_comparison(d, out), latency_distribution(d, out), similarity_distribution(d, out)]
    if (d := _load(results, "suggestion_eval.json")):
        made.append(suggestion_acceptance(d, out))
    if (d := _load(results, "sprint_eval.json")):
        made.append(velocity_tracking(d, out))
    if (d := _load(results, "agent_timeline.json")):
        made.append(agent_timeline(d, out))
    return made
