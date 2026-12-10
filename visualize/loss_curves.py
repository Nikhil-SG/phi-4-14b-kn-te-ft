"""Training and eval loss curves for all Monolingual FT experiments.

Reads metrics history from the MLflow SQLite database or falls back to
``trainer_state.json`` if available, and plots train/eval loss curves
in a 3×2 grid (one subplot per technique).

Saves ``results/plots/loss_curves.png``.

Usage:
    python visualize/loss_curves.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

# Ensure project root is on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TECHNIQUES = ["fft", "lora", "qlora", "dora", "ia3"]
LANGUAGES = ["kannada", "telugu"]
LANG_COLORS = {"kannada": "#1D9E75", "telugu": "#7F77DD"}


def get_history_from_mlflow() -> dict:
    """Fetch metrics history for all Module 1 runs from MLflow DB."""
    history = {}
    for db_name in ["mlflow_1.db", "mlflow.db"]:
        if not Path(db_name).exists():
            continue
        try:
            import mlflow
            from mlflow.tracking import MlflowClient
            
            client = MlflowClient(tracking_uri=f"sqlite:///{db_name}")
            exp = client.get_experiment_by_name("Module1_MonolingualFT")
            if not exp:
                continue
            
            runs = client.search_runs(experiment_ids=[exp.experiment_id])
            for run in runs:
                tags = run.data.tags
                tech = tags.get("technique")
                lang = tags.get("language")
                if not tech or not lang:
                    continue
                
                key = (tech.lower(), lang.lower())
                
                try:
                    train_history = client.get_metric_history(run.info.run_id, "loss")
                    train_data = [(m.step, m.value) for m in train_history]
                except Exception:
                    train_data = []
                    
                try:
                    eval_history = client.get_metric_history(run.info.run_id, "eval_loss")
                    eval_data = [(m.step, m.value) for m in eval_history]
                except Exception:
                    eval_data = []
                    
                if train_data or eval_data:
                    history[key] = {
                        "train": sorted(train_data, key=lambda x: x[0]),
                        "eval": sorted(eval_data, key=lambda x: x[0])
                    }
            if history:
                break
        except Exception as e:
            print(f"[WARNING] Could not fetch loss history from {db_name}: {e}")
    return history


def main() -> None:
    """Generate loss curves for all Monolingual FT experiments."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    axes_flat = axes.flatten()

    # Query metrics from MLflow
    mlflow_history = get_history_from_mlflow()

    for idx, technique in enumerate(TECHNIQUES):
        ax = axes_flat[idx]
        ax.set_title(technique.upper(), fontsize=12, fontweight="bold")
        has_data = False

        for language in LANGUAGES:
            run_key = (technique.lower(), language.lower())
            train_entries = []
            eval_entries = []
            
            if run_key in mlflow_history:
                train_entries = mlflow_history[run_key]["train"]
                eval_entries = mlflow_history[run_key]["eval"]
            
            # Fallback to local files if MLflow didn't yield curves
            if not train_entries and not eval_entries:
                # 1. Primary monitor log: monitor/step_metrics.jsonl
                metrics_jsonl_path = Path(
                    f"results/finetuned_models/module_1_monolingual_ft/{technique}_{language}/monitor/step_metrics.jsonl"
                )
                if metrics_jsonl_path.exists():
                    try:
                        last_eval = None
                        with open(metrics_jsonl_path, "r", encoding="utf-8") as f:
                            for line in f:
                                line = line.strip()
                                if not line:
                                    continue
                                e = json.loads(line)
                                step = e.get("global_step")
                                if step is None:
                                    continue
                                if "train_loss" in e and e["train_loss"] is not None:
                                    train_entries.append((step, float(e["train_loss"])))
                                if "eval_loss" in e and e["eval_loss"] is not None:
                                    val = float(e["eval_loss"])
                                    if val != last_eval:
                                        eval_entries.append((step, val))
                                        last_eval = val
                    except Exception as err:
                        print(f"Error reading {metrics_jsonl_path}: {err}")

                # 2. Secondary fallback: trainer_state.json
                if not train_entries and not eval_entries:
                    trainer_state_path = Path(
                        f"results/finetuned_models/module_1_monolingual_ft/{technique}_{language}/trainer_state.json"
                    )
                    if trainer_state_path.exists():
                        try:
                            state = json.loads(trainer_state_path.read_text(encoding="utf-8"))
                            log_history = state.get("log_history", [])
                            train_entries = [
                                (e["step"], e["loss"])
                                for e in log_history
                                if "loss" in e and "eval_loss" not in e
                            ]
                            eval_entries = [
                                (e["step"], e["eval_loss"])
                                for e in log_history
                                if "eval_loss" in e
                            ]
                        except Exception:
                            pass
            # 3. Tertiary fallback: mlflow_1.db partial data
            if not train_entries and not eval_entries:
                try:
                    import sqlite3
                    mlflow_db = Path("mlflow_1.db")
                    if mlflow_db.exists():
                        conn = sqlite3.connect(str(mlflow_db))
                        cur = conn.cursor()
                        run_name_variants = [
                            f"{technique}_{language}",
                            f"{technique.upper()}_{language.capitalize()}",
                        ]
                        for rn in run_name_variants:
                            cur.execute("""
                                SELECT m.step, m.value
                                FROM metrics m
                                JOIN tags t ON t.run_uuid = m.run_uuid
                                WHERE t.key = 'mlflow.runName' AND t.value = ?
                                AND m.key = 'loss'
                                ORDER BY m.step
                            """, (rn,))
                            rows = cur.fetchall()
                            if rows:
                                train_entries = [(r[0], r[1]) for r in rows]
                                break
                        conn.close()
                except Exception:
                    pass

            color = LANG_COLORS[language]

            if train_entries:
                steps, losses = zip(*train_entries)
                ax.plot(
                    steps,
                    losses,
                    color=color,
                    linestyle="-",
                    linewidth=1.5,
                    label=f"{language} train",
                )
                has_data = True

            if eval_entries:
                steps, losses = zip(*eval_entries)
                ax.plot(
                    steps,
                    losses,
                    color=color,
                    linestyle="--",
                    linewidth=1.5,
                    label=f"{language} eval",
                )
                has_data = True

        ax.set_xlabel("Step", fontsize=10)
        ax.set_ylabel("Loss", fontsize=10)
        if has_data:
            ax.legend(fontsize=8)
        else:
            ax.text(
                0.5, 0.5,
                "Monitoring data\nunavailable",
                transform=ax.transAxes,
                ha="center", va="center",
                fontsize=11, alpha=0.5, style="italic",
            )
        ax.grid(alpha=0.3)

    # Hide unused subplot (index 5)
    axes_flat[5].set_visible(False)

    fig.suptitle(
        "Monolingual FT Training & Eval Loss Curves", fontsize=14, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    # Save
    plots_dir = Path("results/module_1_monolingual_ft/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(plots_dir / "loss_curves.png"), dpi=150)
    plt.close(fig)

    print(f"Saved: results/module_1_monolingual_ft/plots/loss_curves.png")  # noqa: T201


if __name__ == "__main__":
    main()
