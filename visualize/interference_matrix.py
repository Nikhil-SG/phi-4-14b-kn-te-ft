"""Language interference heatmap across all training configurations.

Rows represent training configurations across all modules. Columns are
Kannada and Telugu chrF++ scores. Cell colors are normalized per column;
cell text shows raw chrF++ values.

Saves ``results/plots/interference_matrix.png``.

Usage:
    python visualize/interference_matrix.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Ensure project root is on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Row configuration: (display_label, kannada_experiment_id, telugu_experiment_id)
ROW_CONFIG: list[tuple[str, str | None, str | None]] = [
    ("Base Phi-4 (no fine-tune)", "prestudy_none_kannada", "prestudy_none_telugu"),
    ("Mono LoRA — KN", "monolingual_ft_lora_kannada", None),
    ("Mono LoRA — TE", None, "monolingual_ft_lora_telugu"),
    ("Mono QLoRA — KN", "monolingual_ft_qlora_kannada", None),
    ("Mono QLoRA — TE", None, "monolingual_ft_qlora_telugu"),
    ("Mono DoRA — KN", "monolingual_ft_dora_kannada", None),
    ("Mono DoRA — TE", None, "monolingual_ft_dora_telugu"),
    ("Mono IA³ — KN", "monolingual_ft_ia3_kannada", None),
    ("Mono IA³ — TE", None, "monolingual_ft_ia3_telugu"),
    ("Mono FFT — KN", "monolingual_ft_fft_kannada", None),
    ("Mono FFT — TE", None, "monolingual_ft_fft_telugu"),
    ("Zero-shot TE (after KN training)", None, "sequential_ft_zero_shot_telugu"),
    ("Sequential KN→TE", "sequential_ft_sequential_kannada", "sequential_ft_sequential_telugu"),
    ("Joint equal 50/50", "multilingual_fusion_joint_equal_kannada", "multilingual_fusion_joint_equal_telugu"),
    ("Joint proportional", "multilingual_fusion_joint_proportional_kannada", "multilingual_fusion_joint_proportional_telugu"),
    ("Merged TIES", "multilingual_fusion_merged_ties_kannada", "multilingual_fusion_merged_ties_telugu"),
    ("Merged linear avg", "multilingual_fusion_merged_linear_kannada", "multilingual_fusion_merged_linear_telugu"),
]


def main() -> None:
    """Generate the language interference heatmap."""
    def load_combined_results():
        res = []
        for module in ["module_0_prestudy", "module_1_monolingual_ft", "module_2_sequential_ft", "module_3_multilingual_fusion"]:
            p = Path("results") / module / "results" / "all_results.json"
            if p.exists():
                try:
                    res.extend(json.loads(p.read_text(encoding="utf-8")))
                except Exception:
                    pass
        return res
    results = load_combined_results()

    # Build lookup by experiment_id
    results_by_id: dict[str, dict] = {r["experiment_id"]: r for r in results}

    # Filter configurations that have no data at all in either column (e.g. if joint SFT was skipped)
    filtered_config = []
    for label, kn_id, te_id in ROW_CONFIG:
        has_kn = kn_id and kn_id in results_by_id
        has_te = te_id and te_id in results_by_id
        if has_kn or has_te:
            filtered_config.append((label, kn_id, te_id))

    # Build data matrix
    n_rows = len(filtered_config)
    data = np.full((n_rows, 2), np.nan)
    raw_values = np.full((n_rows, 2), np.nan)
    row_labels: list[str] = []

    for i, (label, kn_id, te_id) in enumerate(filtered_config):
        row_labels.append(label)

        if kn_id and kn_id in results_by_id:
            raw_values[i, 0] = results_by_id[kn_id]["chrf"]
        if te_id and te_id in results_by_id:
            raw_values[i, 1] = results_by_id[te_id]["chrf"]

    # Normalize each column by its max (ignoring NaN)
    for col in range(2):
        col_max = np.nanmax(raw_values[:, col])
        if col_max > 0:
            data[:, col] = raw_values[:, col] / col_max
        else:
            data[:, col] = raw_values[:, col]

    # Build annotation strings (raw chrF++ or "—")
    annot = np.empty((n_rows, 2), dtype=object)
    for i in range(n_rows):
        for j in range(2):
            if np.isnan(raw_values[i, j]):
                annot[i, j] = "—"
            else:
                annot[i, j] = f"{raw_values[i, j]:.1f}"

    # Plot
    fig, ax = plt.subplots(figsize=(9, 11))
    sns.heatmap(
        data,
        ax=ax,
        annot=annot,
        fmt="",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        xticklabels=["Kannada chrF++", "Telugu chrF++"],
        yticklabels=row_labels,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Normalized score (0–1)"},
    )

    ax.set_title(
        "Language Interference Matrix — All Training Configurations",
        fontsize=13,
        pad=12,
    )

    fig.text(
        0.5,
        0.01,
        "Cell color = normalized (0–1) per column.  Cell text = raw chrF++ score.",
        ha="center",
        fontsize=9,
        style="italic",
        alpha=0.7,
    )

    fig.tight_layout(rect=[0, 0.03, 1, 1])

    # Save
    plots_dir = Path("results/module_3_multilingual_fusion/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(plots_dir / "interference_matrix.png"), dpi=150)
    plt.close(fig)

    print(f"Saved: results/module_3_multilingual_fusion/plots/interference_matrix.png")  # noqa: T201


if __name__ == "__main__":
    main()
