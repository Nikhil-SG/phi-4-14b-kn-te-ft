"""Pareto frontier plot — Trainable Params (log) vs chrF++ for Monolingual FT.

Publication-quality scatter plot with log-scale X-axis (trainable parameters),
clearly separated clusters, chrF annotations, and dual legends.

Saves ``results/module_1_monolingual_ft/plots/pareto_frontier.png``.

Usage:
    python visualize/pareto_frontier.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# Ensure project root is on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    """Generate the Pareto frontier scatter plot for Monolingual FT results."""
    results_path = Path("results/module_1_monolingual_ft/results/all_results.json")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    monolingual_ft = [r for r in results if r["module"] == 1]

    if not monolingual_ft:
        raise RuntimeError(
            "No Monolingual FT results found in all_results.json. "
            "Run Monolingual FT before generating Pareto plots."
        )

    # --- Publication color palette (print-friendly, colorblind-safe) ---
    TECH_COLORS = {
        "fft":   "#D62728",   # strong red
        "lora":  "#2CA02C",   # green
        "dora":  "#7B4FBF",   # purple
        "qlora": "#1F77B4",   # blue
        "ia3":   "#FF7F0E",   # orange
    }
    TECH_LABELS = {
        "fft": "FFT (100%)",
        "lora": "LoRA (0.15%)",
        "dora": "DoRA (0.15%)",
        "qlora": "QLoRA (0.27%)",
        "ia3": "IA³ (0.005%)",
    }
    LANG_MARKERS = {"kannada": "o", "telugu": "s"}
    LANG_LABELS = {"kannada": "Kannada", "telugu": "Telugu"}

    # --- Figure setup ---
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.set_facecolor("#FAFAFA")
    fig.patch.set_facecolor("white")

    # --- Plot each data point ---
    for r in monolingual_ft:
        x = r["trainable_params_M"]
        y = r["chrf"]
        tech = r["technique"]
        lang = r["language"]

        ax.scatter(
            x, y,
            c=TECH_COLORS.get(tech, "#333333"),
            marker=LANG_MARKERS.get(lang, "o"),
            s=180,
            zorder=5,
            edgecolors="white",
            linewidths=1.2,
            alpha=0.92,
        )

    # --- Smart annotation: offset labels to avoid overlap ---
    # Group by technique to place a single clear label per technique
    tech_avg = {}
    for r in monolingual_ft:
        tech = r["technique"]
        if tech not in tech_avg:
            tech_avg[tech] = {"x": [], "y": []}
        tech_avg[tech]["x"].append(r["trainable_params_M"])
        tech_avg[tech]["y"].append(r["chrf"])

    # Annotation offsets (manually tuned for each technique cluster)
    OFFSETS = {
        "qlora": (-25, -18),
        "ia3":   (12, -5),
        "lora":  (12, -12),
        "dora":  (12, 6),
        "fft":   (-50, 10),
    }

    for tech, data in tech_avg.items():
        avg_x = np.mean(data["x"])
        avg_y = np.mean(data["y"])
        label = TECH_LABELS.get(tech, tech.upper())
        offset = OFFSETS.get(tech, (10, 5))

        # Draw annotation with arrow
        ax.annotate(
            label,
            xy=(avg_x, avg_y),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            color=TECH_COLORS.get(tech, "#333"),
            arrowprops=dict(
                arrowstyle="-",
                color=TECH_COLORS.get(tech, "#333"),
                alpha=0.5,
                lw=0.8,
            ),
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="white",
                edgecolor=TECH_COLORS.get(tech, "#333"),
                alpha=0.85,
                linewidth=0.6,
            ),
        )

    # --- Annotate individual chrF values ---
    for r in monolingual_ft:
        x = r["trainable_params_M"]
        y = r["chrf"]
        lang_short = "KN" if r["language"] == "kannada" else "TE"
        # Small chrF label below each point
        ax.text(
            x, y - 0.45,
            f"{y:.1f}",
            fontsize=7,
            ha="center",
            va="top",
            alpha=0.7,
            color="#444",
        )

    # --- Compute and draw Pareto frontier ---
    sorted_by_params = sorted(monolingual_ft, key=lambda r: r["trainable_params_M"])
    frontier = []
    best_chrf = -1.0
    for r in sorted_by_params:
        if r["chrf"] > best_chrf:
            frontier.append(r)
            best_chrf = r["chrf"]

    on_frontier_ids = {r["experiment_id"] for r in frontier}

    if len(frontier) >= 2:
        f_params = [r["trainable_params_M"] for r in frontier]
        f_chrf = [r["chrf"] for r in frontier]
        ax.plot(
            f_params,
            f_chrf,
            color="#888888",
            linestyle="--",
            linewidth=1.8,
            alpha=0.5,
            label="Pareto frontier",
            zorder=2,
        )

    # --- Shaded efficiency zones ---
    ax.axhspan(28, 30, color="#D62728", alpha=0.04, zorder=0)
    ax.axhspan(26, 28, color="#2CA02C", alpha=0.04, zorder=0)
    ax.axhspan(23.5, 26, color="#1F77B4", alpha=0.04, zorder=0)

    # Zone labels
    ax.text(0.5, 29.3, "High Quality Zone (FFT)", fontsize=8, alpha=0.35, style="italic",
            transform=ax.get_yaxis_transform())
    ax.text(0.5, 27.2, "Efficient Zone (LoRA / DoRA)", fontsize=8, alpha=0.35, style="italic",
            transform=ax.get_yaxis_transform())
    ax.text(0.5, 24.8, "Budget Zone (QLoRA / IA³)", fontsize=8, alpha=0.35, style="italic",
            transform=ax.get_yaxis_transform())

    # --- Build legends ---
    tech_handles = []
    for tech in ["fft", "dora", "lora", "qlora", "ia3"]:
        color = TECH_COLORS[tech]
        has_tech = any(r["technique"] == tech for r in monolingual_ft)
        if has_tech:
            h = ax.scatter([], [], c=color, s=90, label=TECH_LABELS[tech],
                           edgecolors="white", linewidths=0.8)
            tech_handles.append(h)

    lang_handles = []
    for lang, marker in LANG_MARKERS.items():
        h = ax.scatter(
            [], [], c="#666", marker=marker, s=90,
            label=LANG_LABELS[lang], edgecolors="white", linewidths=0.8,
        )
        lang_handles.append(h)

    legend1 = ax.legend(
        handles=tech_handles,
        title="Technique (trainable %)",
        loc="center left",
        fontsize=8.5,
        title_fontsize=9,
        framealpha=0.9,
        edgecolor="#ccc",
    )
    ax.add_artist(legend1)
    ax.legend(
        handles=lang_handles,
        title="Language",
        loc="lower right",
        fontsize=8.5,
        title_fontsize=9,
        framealpha=0.9,
        edgecolor="#ccc",
    )

    # --- Axis formatting ---
    ax.set_xscale("log")
    ax.set_xlabel("Trainable Parameters (M, log scale)", fontsize=12, fontweight="bold")
    ax.set_ylabel("chrF++ Score", fontsize=12, fontweight="bold")
    ax.set_title(
        "Quality–Efficiency Pareto Frontier: SFT Techniques on Phi-4 (14B)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    # Better tick formatting for log scale
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f"{x:,.0f}M" if x >= 1 else f"{x:.2f}M"
    ))
    ax.tick_params(axis="both", labelsize=10)

    # Grid
    ax.grid(alpha=0.2, linestyle="-", linewidth=0.5)
    ax.set_axisbelow(True)

    # Y limits with padding
    all_chrf = [r["chrf"] for r in monolingual_ft]
    ax.set_ylim(min(all_chrf) - 1.0, max(all_chrf) + 1.2)

    fig.tight_layout()

    # --- Save ---
    plots_dir = Path("results/module_1_monolingual_ft/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(plots_dir / "pareto_frontier.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Save data
    pareto_data = [
        {
            "experiment_id": r["experiment_id"],
            "technique": r["technique"],
            "language": r["language"],
            "chrf": r["chrf"],
            "trainable_params_M": r["trainable_params_M"],
            "peak_vram_gb": r["peak_vram_gb"],
            "on_frontier": r["experiment_id"] in on_frontier_ids,
        }
        for r in monolingual_ft
    ]
    (plots_dir / "pareto_frontier_data.json").write_text(
        json.dumps(pareto_data, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Saved: results/module_1_monolingual_ft/plots/pareto_frontier.png")  # noqa: T201


if __name__ == "__main__":
    main()
