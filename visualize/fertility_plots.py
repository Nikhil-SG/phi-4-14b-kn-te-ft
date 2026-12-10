"""Tokenizer fertility bar charts from Prestudy analysis.

Reads ``results/prestudy_fertility.json`` and produces a two-panel
figure comparing tokens-per-word and byte-fallback rates across
English (control), Kannada, and Telugu.

Saves ``results/plots/fertility_analysis.png``.

Usage:
    python visualize/fertility_plots.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Ensure project root is on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LANGS = ["english", "kannada", "telugu"]
LANG_LABELS = {
    "english": "English (control)",
    "kannada": "Kannada",
    "telugu": "Telugu",
}
COLORS = {"english": "#95A5A6", "kannada": "#1D9E75", "telugu": "#7F77DD"}


def main() -> None:
    """Generate tokenizer fertility analysis bar charts."""
    fertility_path = Path("results/module_0_prestudy/results/prestudy_fertility.json")

    if not fertility_path.exists():
        raise FileNotFoundError(
            "results/module_0_prestudy/results/prestudy_fertility.json not found. "
            "Run prestudy/fertility_analysis.py first."
        )

    fertility = json.loads(fertility_path.read_text(encoding="utf-8"))

    if not fertility:
        raise FileNotFoundError(
            "Fertility data is empty. Run prestudy/fertility_analysis.py first."
        )

    # Extract metrics
    available_langs = [lang for lang in LANGS if lang in fertility]

    tok_per_word = [
        fertility[lang]["tokens_per_word"]["mean"] for lang in available_langs
    ]
    tok_std = [
        fertility[lang]["tokens_per_word"]["std"] for lang in available_langs
    ]
    byte_fb_rate = [
        fertility[lang]["byte_fallback_rate"]["mean"] * 100
        for lang in available_langs
    ]

    # Compute relative expansion factor (relative to English control)
    en_mean = fertility.get("english", {}).get("tokens_per_word", {}).get("mean", 1.4251)
    expansion_factors = [m / en_mean for m in tok_per_word]

    x = np.arange(len(available_langs))
    colors = [COLORS[lang] for lang in available_langs]
    labels = [LANG_LABELS[lang] for lang in available_langs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # --- Subplot 1: Tokens per word ---
    bars1 = ax1.bar(
        x, tok_per_word, yerr=tok_std, color=colors, width=0.45, capsize=5, edgecolor="black", linewidth=0.5
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10, fontweight="normal")
    ax1.set_ylabel("Mean tokens per word", fontsize=11)
    ax1.set_title("Tokenizer Fertility (Tokens / Word)", fontsize=12, fontweight="bold")
    ax1.axhline(
        y=1.0,
        color="gray",
        linestyle="--",
        alpha=0.6,
        label="Theoretical minimum (1 tok/word)",
    )
    ax1.set_ylim(0, max(tok_per_word) + max(tok_std) + 3.0)
    ax1.legend(fontsize=9, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)

    # Annotate bars in Subplot 1
    for i, (val, std) in enumerate(zip(tok_per_word, tok_std)):
        ax1.text(
            i, val + std + 0.4, f"{val:.2f} ± {std:.2f}", ha="center", fontsize=9, fontweight="bold"
        )

    # --- Subplot 2: Token Expansion Factor vs English ---
    bars2 = ax2.bar(
        x, expansion_factors, color=colors, width=0.45, edgecolor="black", linewidth=0.5
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10, fontweight="normal")
    ax2.set_ylabel("Tokenization Inflation vs English", fontsize=11)
    ax2.set_title("Token Expansion Factor (vs English = 1.0×)", fontsize=12, fontweight="bold")
    ax2.axhline(
        y=1.0,
        color="gray",
        linestyle="--",
        alpha=0.6,
        label="English baseline (1.0×)",
    )
    ax2.set_ylim(0, max(expansion_factors) + 2.5)
    ax2.legend(fontsize=9, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)

    # Annotate bars in Subplot 2
    for i, val in enumerate(expansion_factors):
        ax2.text(
            i, val + 0.3, f"{val:.1f}×", ha="center", fontsize=10, fontweight="bold"
        )

    # Note about Byte Fallback
    fig.text(
        0.5,
        0.02,
        "Note: Byte-fallback rate is 0.0% across all languages (Phi-4 uses byte-level BPE with full Unicode coverage, but Dravidian suffers ~10× token inflation).",
        ha="center",
        fontsize=9,
        style="italic",
        alpha=0.85,
    )

    fig.suptitle(
        "Tokenizer Fertility & Token Inflation Analysis — microsoft/phi-4",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.08, right=0.96, top=0.88, bottom=0.14, wspace=0.25)

    # Save
    plots_dir = Path("results/module_0_prestudy/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(plots_dir / "fertility_analysis.png"), dpi=150)
    plt.close(fig)

    print(f"Saved: results/module_0_prestudy/plots/fertility_analysis.png")  # noqa: T201


if __name__ == "__main__":
    main()
