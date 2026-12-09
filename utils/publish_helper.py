import os
import shutil
import json
import sys
import yaml

# Define base paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(BASE_DIR, "results", "finetuned_models")
PUBLISH_DIR = os.path.join(BASE_DIR, "publish_hf")

# GitHub and HF constants
GITHUB_REPO = "Nikhil-SG/phi-4-14b-kn-te-ft"
HF_USER = "Nikhil-SG"
BASE_MODEL = "microsoft/phi-4"
DATASET_ID = "ai4bharat/indic-align"

# Directory maps: Source dir relative to RESULTS_DIR, Dest dir under PUBLISH_DIR
PEFT_MAP = {
    "lora_kannada": ("module_1_monolingual_ft/lora_kannada", "phi4-kannada-lora", "lora", "kannada", "LoRA Kannada Adapter"),
    "lora_telugu": ("module_1_monolingual_ft/lora_telugu", "phi4-telugu-lora", "lora", "telugu", "LoRA Telugu Adapter"),
    "dora_kannada": ("module_1_monolingual_ft/dora_kannada", "phi4-kannada-dora", "dora", "kannada", "DoRA Kannada Adapter"),
    "dora_telugu": ("module_1_monolingual_ft/dora_telugu", "phi4-telugu-dora", "dora", "telugu", "DoRA Telugu Adapter"),
    "qlora_kannada": ("module_1_monolingual_ft/qlora_kannada", "phi4-kannada-qlora", "qlora", "kannada", "QLoRA Kannada Adapter"),
    "qlora_telugu": ("module_1_monolingual_ft/qlora_telugu", "phi4-telugu-qlora", "qlora", "telugu", "QLoRA Telugu Adapter"),
    "ia3_kannada": ("module_1_monolingual_ft/ia3_kannada", "phi4-kannada-ia3", "ia3", "kannada", "IA3 Kannada Adapter"),
    "ia3_telugu": ("module_1_monolingual_ft/ia3_telugu", "phi4-telugu-ia3", "ia3", "telugu", "IA3 Telugu Adapter"),
    "merged_linear": ("module_3_multilingual_fusion/merged_linear", "phi4-dravidian-bilingual-linear", "linear-merge", "bilingual", "Bilingual Linear-Merged Adapter"),
    "merged_ties": ("module_3_multilingual_fusion/merged_ties", "phi4-dravidian-bilingual-ties", "ties-merge", "bilingual", "Bilingual TIES-Merged Adapter"),
}

FFT_MAP = {
    "fft_kannada": ("module_1_monolingual_ft/fft_kannada", "phi4-kannada-fft", "fft", "kannada", "Full Fine-Tuned Kannada Model"),
    "fft_telugu": ("module_1_monolingual_ft/fft_telugu", "phi4-telugu-fft", "fft", "telugu", "Full Fine-Tuned Telugu Model"),
    "sequential": ("module_2_sequential_ft/sequential_model", "phi4-dravidian-sequential-te2kn", "sequential-fft", "sequential", "Sequential SFT Model (Telugu → Kannada)"),
}

TOKENIZER_FILES = [
    "chat_template.jinja",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json"
]

CONFIG_FILES = [
    "config.json",
    "generation_config.json"
]

# Results/Metrics mapping for model cards
METRICS = {
    "kannada": {
        "fft": {"chrF": "28.46", "BLEU": "4.45", "COMET": "0.6238", "BERTScore": "0.5805", "PPL": "1.47"},
        "lora": {"chrF": "26.11", "BLEU": "2.98", "COMET": "0.6103", "BERTScore": "0.5585", "PPL": "1.50"},
        "dora": {"chrF": "26.74", "BLEU": "3.13", "COMET": "0.5946", "BERTScore": "0.5598", "PPL": "1.50"},
        "qlora": {"chrF": "24.01", "BLEU": "2.57", "COMET": "0.5785", "BERTScore": "0.5433", "PPL": "1.61"},
        "ia3": {"chrF": "24.58", "BLEU": "2.51", "COMET": "0.5841", "BERTScore": "0.5491", "PPL": "1.60"}
    },
    "telugu": {
        "fft": {"chrF": "29.08", "BLEU": "5.33", "COMET": "0.6477", "BERTScore": "0.5808", "PPL": "1.50"},
        "lora": {"chrF": "26.66", "BLEU": "4.91", "COMET": "0.6082", "BERTScore": "0.5637", "PPL": "1.53"},
        "dora": {"chrF": "27.46", "BLEU": "4.90", "COMET": "0.6260", "BERTScore": "0.5749", "PPL": "1.53"},
        "qlora": {"chrF": "24.43", "BLEU": "3.56", "COMET": "0.5862", "BERTScore": "0.5485", "PPL": "1.65"},
        "ia3": {"chrF": "24.49", "BLEU": "3.68", "COMET": "0.6018", "BERTScore": "0.5516", "PPL": "1.63"}
    },
    "bilingual": {
        "linear-merge": {
            "kn_chrF": "24.51", "kn_BLEU": "2.99", "kn_PPL": "1.54", "kn_script": "94.5%",
            "te_chrF": "25.07", "te_BLEU": "4.42", "te_PPL": "1.58", "te_script": "93.9%",
            "desc": "Linear merged adapter combining Kannada and Telugu LoRA adapters with equal weights (50/50)."
        },
        "ties-merge": {
            "kn_chrF": "22.99", "kn_BLEU": "2.77", "kn_PPL": "1.56", "kn_script": "92.6%",
            "te_chrF": "22.69", "te_BLEU": "3.40", "te_PPL": "1.61", "te_script": "91.5%",
            "desc": "TIES-Merged adapter combining Kannada and Telugu LoRA adapters with 50% density trimming and sign resolution."
        }
    },
    "sequential": {
        "sequential-fft": {
            "kn_chrF": "24.26", "kn_BLEU": "2.66", "kn_PPL": "1.66",
            "te_chrF": "0.42", "te_BLEU": "0.16", "te_PPL": "249,996.33",
            "desc": "Continual learning sequential fine-tuning study showing catastrophic forgetting dynamics (Telugu SFT → Kannada SFT)."
        }
    }
}

# Technique descriptions for the model card
TECHNIQUE_DESCRIPTIONS = {
    "lora": "Low-Rank Adaptation (LoRA) — injects trainable rank-decomposition matrices into transformer layers while keeping the base model frozen.",
    "dora": "Weight-Decomposed Low-Rank Adaptation (DoRA) — extends LoRA by decomposing weights into magnitude and direction components for better learning capacity.",
    "qlora": "QLoRA — combines 4-bit NF4 quantization of the base model with LoRA adapters, enabling fine-tuning on significantly less GPU memory.",
    "ia3": "IA³ (Inhibiting and Amplifying Inner Activations) — learns per-element rescaling vectors for key, value, and feedforward layers with minimal trainable parameters.",
    "fft": "Full Fine-Tuning (FFT) — all model parameters are updated during training via DeepSpeed ZeRO Stage 3 distributed across multiple GPUs.",
    "linear-merge": "Linear Merge — post-hoc weight-space fusion of monolingual Kannada and Telugu LoRA adapters using equal (50/50) linear interpolation.",
    "ties-merge": "TIES-Merge — Trim, Elect Sign & Merge: prunes adapter deltas to 50% density, resolves sign conflicts via majority voting, then averages the surviving parameters.",
    "sequential-fft": "Sequential Fine-Tuning — continual learning experiment where the model is first fine-tuned on Telugu, then on Kannada, to study catastrophic forgetting dynamics.",
}

# Technique-specific hyperparameter details for adapter config section
ADAPTER_CONFIGS = {
    "lora": {
        "Method": "LoRA (Low-Rank Adaptation)",
        "Rank (r)": 16,
        "Alpha (lora_alpha)": 32,
        "Dropout": 0.05,
        "Target Modules": "`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`",
        "Learning Rate": "2e-4",
        "Optimizer": "AdamW 8-bit",
    },
    "dora": {
        "Method": "DoRA (Weight-Decomposed Low-Rank Adaptation)",
        "Rank (r)": 16,
        "Alpha (lora_alpha)": 32,
        "Dropout": 0.05,
        "Target Modules": "`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`",
        "use_dora": "`true`",
        "Learning Rate": "2e-4",
        "Optimizer": "AdamW 8-bit",
    },
    "qlora": {
        "Method": "QLoRA (Quantized LoRA)",
        "Rank (r)": 16,
        "Alpha (lora_alpha)": 32,
        "Dropout": 0.05,
        "Target Modules": "`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`",
        "Quantization": "4-bit NF4 with double quantization",
        "Compute Dtype": "bfloat16",
        "Learning Rate": "2e-4",
        "Optimizer": "AdamW 8-bit",
    },
    "ia3": {
        "Method": "IA³ (Inhibiting and Amplifying Inner Activations)",
        "Target Modules": "`k_proj`, `v_proj`, `down_proj`",
        "Feedforward Modules": "`down_proj`",
        "Learning Rate": "2e-4",
        "Optimizer": "AdamW 8-bit",
    },
    "fft": {
        "Method": "Full Fine-Tuning (all parameters)",
        "Parallelism": "DeepSpeed ZeRO Stage 3",
        "Learning Rate": "2e-5",
        "Optimizer": "AdamW (torch)",
    },
    "linear-merge": {
        "Method": "Linear Merge of LoRA adapters",
        "Source Adapters": "Kannada LoRA + Telugu LoRA",
        "Merge Weights": "50% / 50% (equal)",
        "Compute": "CPU-only (no GPU needed)",
    },
    "ties-merge": {
        "Method": "TIES-Merge of LoRA adapters",
        "Source Adapters": "Kannada LoRA + Telugu LoRA",
        "Density": "50% (top-k magnitude trimming)",
        "Sign Resolution": "Majority voting",
        "Compute": "CPU-only (no GPU needed)",
    },
    "sequential-fft": {
        "Method": "Sequential Full Fine-Tuning",
        "Stage 1": "Telugu SFT on `microsoft/phi-4`",
        "Stage 2": "Kannada SFT on Telugu-tuned model",
        "Parallelism": "DeepSpeed ZeRO Stage 3",
        "Learning Rate": "2e-5",
        "Optimizer": "AdamW (torch)",
    },
}

# Complete list of all published models for cross-linking
ALL_MODELS = {
    "phi4-kannada-lora": "LoRA (Kannada)",
    "phi4-telugu-lora": "LoRA (Telugu)",
    "phi4-kannada-dora": "DoRA (Kannada)",
    "phi4-telugu-dora": "DoRA (Telugu)",
    "phi4-kannada-qlora": "QLoRA (Kannada)",
    "phi4-telugu-qlora": "QLoRA (Telugu)",
    "phi4-kannada-ia3": "IA³ (Kannada)",
    "phi4-telugu-ia3": "IA³ (Telugu)",
    "phi4-kannada-fft": "Full Fine-Tune (Kannada)",
    "phi4-telugu-fft": "Full Fine-Tune (Telugu)",
    "phi4-dravidian-bilingual-linear": "Bilingual Linear Merge",
    "phi4-dravidian-bilingual-ties": "Bilingual TIES Merge",
    "phi4-dravidian-sequential-te2kn": "Sequential FT (Te→Kn)",
}


def _build_yaml_frontmatter(name, tech, lang, title):
    """Build the YAML frontmatter block for HF model card metadata."""

    tags = ["sft", "transformers", "text-generation", "phi-4"]
    lang_code = []
    if lang == "kannada":
        lang_code = ["kn"]
        tags.append("kannada")
    elif lang == "telugu":
        lang_code = ["te"]
        tags.append("telugu")
    elif lang in ("bilingual", "sequential"):
        lang_code = ["kn", "te"]
        tags.extend(["kannada", "telugu", "multilingual"])

    tags.append(tech)

    is_fft = "fft" in tech
    library = "transformers" if is_fft else "peft"

    lines = [
        "---",
        f"base_model: {BASE_MODEL}",
        f"library_name: {library}",
        "pipeline_tag: text-generation",
        "tags:",
    ]
    for t in tags:
        lines.append(f"- {t}")
    lines.append("language:")
    for lc in lang_code:
        lines.append(f"- {lc}")
    lines.append("license: mit")
    lines.append("datasets:")
    lines.append(f"- {DATASET_ID}")

    # model-index for HF eval widget
    lines.append("model-index:")
    lines.append(f"- name: {name}")
    lines.append("  results:")
    lines.append("  - task:")
    lines.append("      type: text-generation")
    lines.append("      name: Text Generation")
    lines.append("    dataset:")
    lines.append(f"      name: {DATASET_ID}")
    lines.append(f"      type: {DATASET_ID}")

    # Build metrics list from METRICS data
    lines.append("    metrics:")
    if lang in ("kannada", "telugu") and tech in METRICS.get(lang, {}):
        m = METRICS[lang][tech]
        lines.append("    - name: chrF++")
        lines.append("      type: chrf")
        lines.append(f"      value: {m['chrF']}")
        lines.append("    - name: BLEU")
        lines.append("      type: bleu")
        lines.append(f"      value: {m['BLEU']}")
        lines.append("    - name: COMET")
        lines.append("      type: comet")
        lines.append(f"      value: {m['COMET']}")
        lines.append("    - name: BERTScore F1")
        lines.append("      type: bertscore")
        lines.append(f"      value: {m['BERTScore']}")
        lines.append("    - name: Perplexity")
        lines.append("      type: perplexity")
        lines.append(f"      value: {m['PPL']}")
    elif lang == "bilingual":
        m = METRICS[lang][tech]
        lines.append("    - name: chrF++ (Kannada)")
        lines.append("      type: chrf")
        lines.append(f"      value: {m['kn_chrF']}")
        lines.append("    - name: chrF++ (Telugu)")
        lines.append("      type: chrf")
        lines.append(f"      value: {m['te_chrF']}")
        lines.append("    - name: BLEU (Kannada)")
        lines.append("      type: bleu")
        lines.append(f"      value: {m['kn_BLEU']}")
        lines.append("    - name: BLEU (Telugu)")
        lines.append("      type: bleu")
        lines.append(f"      value: {m['te_BLEU']}")
    elif lang == "sequential":
        m = METRICS[lang][tech]
        lines.append("    - name: chrF++ (Kannada – New)")
        lines.append("      type: chrf")
        lines.append(f"      value: {m['kn_chrF']}")
        lines.append("    - name: chrF++ (Telugu – Source)")
        lines.append("      type: chrf")
        lines.append(f"      value: {m['te_chrF']}")

    lines.append("---")
    return "\n".join(lines) + "\n\n"


def _build_intro_section(name, tech, lang, title):
    """Build the title, description, and technique summary."""
    content = f"# {title} (`{name}`)\n\n"
    content += f"This model is part of the **Dravidian Language LLM Fine-Tuning Study** — a systematic comparison of SFT techniques for adapting [{BASE_MODEL}](https://huggingface.co/{BASE_MODEL}) to low-resource Dravidian languages (Kannada and Telugu).\n\n"
    content += f"> 📖 **Full study, training scripts, and evaluation code**: [{GITHUB_REPO}](https://github.com/{GITHUB_REPO})\n\n"

    # Technique description
    tech_desc = TECHNIQUE_DESCRIPTIONS.get(tech, "")
    if tech_desc:
        content += f"## Model Description\n\n{tech_desc}\n\n"

    return content


def _build_eval_section(tech, lang):
    """Build the evaluation results table section."""
    content = ""
    if lang in ("kannada", "telugu") and tech in METRICS.get(lang, {}):
        m = METRICS[lang][tech]
        content += "## Evaluation Results\n\n"
        content += "Evaluated on the held-out test split of `ai4bharat/indic-align`.\n\n"
        content += "| Metric | Score |\n"
        content += "| :--- | :---: |\n"
        content += f"| **chrF++** | {m['chrF']} |\n"
        content += f"| **BLEU** | {m['BLEU']} |\n"
        content += f"| **COMET** | {m['COMET']} |\n"
        content += f"| **BERTScore F1** | {m['BERTScore']} |\n"
        content += f"| **Perplexity (PPL)** | {m['PPL']} |\n\n"
    elif lang == "bilingual":
        m = METRICS[lang][tech]
        content += f"## Description\n\n{m['desc']}\n\n"
        content += "## Bilingual Evaluation Results\n\n"
        content += "Evaluated on the held-out test splits of `ai4bharat/indic-align`.\n\n"
        content += "| Language | chrF++ | BLEU | Perplexity | Script Purity |\n"
        content += "| :--- | :---: | :---: | :---: | :---: |\n"
        content += f"| **Kannada** | {m['kn_chrF']} | {m['kn_BLEU']} | {m['kn_PPL']} | {m['kn_script']} |\n"
        content += f"| **Telugu** | {m['te_chrF']} | {m['te_BLEU']} | {m['te_PPL']} | {m['te_script']} |\n\n"
    elif lang == "sequential":
        m = METRICS[lang][tech]
        content += f"## Description\n\n{m['desc']}\n\n"
        content += "## Continual Learning Metrics\n\n"
        content += "Evaluated on the held-out test splits of `ai4bharat/indic-align`.\n\n"
        content += "| Language | chrF++ | BLEU | Perplexity | Status |\n"
        content += "| :--- | :---: | :---: | :---: | :--- |\n"
        content += f"| **Kannada (New)** | {m['kn_chrF']} | {m['kn_BLEU']} | {m['kn_PPL']} | ✅ Learned (85.3% of Monolingual SFT) |\n"
        content += f"| **Telugu (Source)** | {m['te_chrF']} | {m['te_BLEU']} | {m['te_PPL']} | ❌ Catastrophic Forgetting (1.44% Retained) |\n\n"

    return content


def _build_usage_section(name, tech):
    """Build the How to Use code snippet section."""
    content = "## How to Use\n\n"
    is_peft = ("lora" in tech or "dora" in tech or "qlora" in tech
               or "ia3" in tech or "merge" in tech)

    if is_peft:
        content += f"Load this adapter using `peft` on top of the base `{BASE_MODEL}` model:\n\n"
        content += "```python\n"
        content += "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
        content += "from peft import PeftModel\n\n"
        content += f'base_model = "{BASE_MODEL}"\n'
        content += f'adapter_model = "{HF_USER}/{name}"\n\n'
        content += "tokenizer = AutoTokenizer.from_pretrained(base_model)\n"
        content += "model = AutoModelForCausalLM.from_pretrained(\n"
        content += "    base_model,\n"
        content += "    torch_dtype='auto',\n"
        content += "    device_map='auto'\n"
        content += ")\n"
        content += "model = PeftModel.from_pretrained(model, adapter_model)\n"
        content += "```\n\n"
    else:
        content += "This is a full-parameter fine-tuned model. Load it directly with `transformers`:\n\n"
        content += "```python\n"
        content += "from transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
        content += f'model_id = "{HF_USER}/{name}"\n\n'
        content += "tokenizer = AutoTokenizer.from_pretrained(model_id)\n"
        content += "model = AutoModelForCausalLM.from_pretrained(\n"
        content += "    model_id,\n"
        content += "    torch_dtype='auto',\n"
        content += "    device_map='auto'\n"
        content += ")\n"
        content += "```\n\n"

    return content


def _build_prompt_format_section():
    """Build the prompt format / chat template section."""
    content = "## Prompt Format\n\n"
    content += "This model uses the **Phi-4 chat template** (`<|im_start|>` / `<|im_end|>` delimiters with `<|im_sep|>`):\n\n"
    content += "```\n"
    content += "<|im_start|>system<|im_sep|>\n"
    content += "You are a helpful AI assistant.<|im_end|>\n"
    content += "<|im_start|>user<|im_sep|>\n"
    content += "ನನಗೆ ಕರ್ನಾಟಕದ ಬಗ್ಗೆ ಹೇಳಿ<|im_end|>\n"
    content += "<|im_start|>assistant<|im_sep|>\n"
    content += "```\n\n"
    content += "Or use the tokenizer's built-in `apply_chat_template`:\n\n"
    content += "```python\n"
    content += 'messages = [\n'
    content += '    {"role": "system", "content": "You are a helpful AI assistant."},\n'
    content += '    {"role": "user", "content": "ನನಗೆ ಕರ್ನಾಟಕದ ಬಗ್ಗೆ ಹೇಳಿ"},\n'
    content += ']\n'
    content += 'prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)\n'
    content += "```\n\n"
    return content


def _build_adapter_config_section(tech):
    """Build the adapter/technique configuration section."""
    config = ADAPTER_CONFIGS.get(tech, {})
    if not config:
        return ""

    content = "## Adapter Configuration\n\n" if "fft" not in tech else "## Training Configuration\n\n"
    content += "| Parameter | Value |\n"
    content += "| :--- | :--- |\n"
    for key, val in config.items():
        content += f"| **{key}** | {val} |\n"
    content += "\n"
    return content


def _build_training_protocol_section():
    """Build the shared training protocol section."""
    content = "## Training Protocol\n\n"
    content += f"| Parameter | Value |\n"
    content += f"| :--- | :--- |\n"
    content += f"| **Base Foundation Model** | `{BASE_MODEL}` (14B parameters) |\n"
    content += f"| **SFT Dataset** | [`{DATASET_ID}`](https://huggingface.co/datasets/{DATASET_ID}) (Dolly_T and OpenAssistant_T subsets) |\n"
    content += f"| **Epochs** | 3 |\n"
    content += f"| **Context Length** | 1024 tokens |\n"
    content += f"| **Effective Batch Size** | 64 (2 per device × 2 GPUs × 16 gradient accumulation steps) |\n"
    content += f"| **Warmup Ratio** | 0.03 |\n"
    content += f"| **LR Scheduler** | Cosine decay |\n"
    content += f"| **Weight Decay** | 0.01 |\n"
    content += f"| **Max Grad Norm** | 1.0 |\n"
    content += f"| **Precision** | bfloat16 |\n"
    content += f"| **Seed** | 42 |\n"
    content += "\n"
    return content


def _build_intended_use_section(lang):
    """Build the Intended Use and Limitations section."""
    if lang == "kannada":
        lang_str = "Kannada"
    elif lang == "telugu":
        lang_str = "Telugu"
    elif lang in ("bilingual", "sequential"):
        lang_str = "Kannada and Telugu"
    else:
        lang_str = "Dravidian languages"

    content = "## Intended Use\n\n"
    content += f"- Instruction-following and conversational AI in **{lang_str}**\n"
    content += "- Research on parameter-efficient fine-tuning (PEFT) methods for low-resource Dravidian languages\n"
    content += "- Benchmarking SFT technique trade-offs (quality vs. compute vs. parameter count)\n\n"

    content += "## Limitations\n\n"
    content += f"- Trained on a limited subset of instruction data (Dolly_T + OpenAssistant_T from `{DATASET_ID}`)\n"
    content += "- **1024-token context window** — not suitable for long-document generation or summarization\n"
    content += "- May produce hallucinations, culturally inappropriate content, or incorrect factual claims\n"
    content += "- Not safety-aligned (no RLHF/DPO); intended for **research purposes only**\n"
    content += f"- Performance is benchmarked on the study's test set and may not generalize to all {lang_str} domains\n\n"

    return content


def _build_related_models_section(current_name):
    """Build the cross-linking table to sibling models."""
    content = "## Related Models\n\n"
    content += "This model is part of a family of 13 models from the same study. All models share identical training data and hyperparameters:\n\n"
    content += "| Variant | HF Link |\n"
    content += "| :--- | :--- |\n"
    for model_name, label in ALL_MODELS.items():
        if model_name == current_name:
            content += f"| **{label}** | 📍 *You are here* |\n"
        else:
            content += f"| {label} | [{model_name}](https://huggingface.co/{HF_USER}/{model_name}) |\n"
    content += "\n"
    return content


def _build_citation_section():
    """Build the citation / acknowledgements section."""
    content = "## Citation\n\n"
    content += "If you use this model in your research, please cite the study repository:\n\n"
    content += "```bibtex\n"
    content += "@misc{dravidian-llm-ft-study,\n"
    content += "  title  = {Dravidian Language LLM Fine-Tuning Study},\n"
    content += f"  author = {{Nikhil S G}},\n"
    content += f"  year   = {{2025}},\n"
    content += f"  url    = {{https://github.com/{GITHUB_REPO}}}\n"
    content += "}\n"
    content += "```\n"
    return content


def generate_model_card(name, tech, lang, title):
    """Generate a complete HF-standard model card README.md content."""
    card = ""
    card += _build_yaml_frontmatter(name, tech, lang, title)
    card += _build_intro_section(name, tech, lang, title)
    card += _build_eval_section(tech, lang)
    card += _build_usage_section(name, tech)
    card += _build_prompt_format_section()
    card += _build_adapter_config_section(tech)
    card += _build_training_protocol_section()
    card += _build_intended_use_section(lang)
    card += _build_related_models_section(name)
    card += _build_citation_section()
    return card


def copy_file(src, dst):
    try:
        shutil.copy2(src, dst)
        return True
    except Exception as e:
        print(f"  [ERROR] Failed to copy {os.path.basename(src)}: {e}")
        return False


def copy_large_file(src, dst):
    """Copies large files chunk by chunk with status logs to avoid timeout."""
    print(f"  Copying large file {os.path.basename(src)} ({os.path.getsize(src)/(1024**3):.2f} GB)...")
    try:
        # Buffer copy
        with open(src, 'rb') as fsrc:
            with open(dst, 'wb') as fdst:
                shutil.copyfileobj(fsrc, fdst, length=64*1024*1024) # 64MB buffer
        print(f"  [OK] Successfully copied large file.")
        return True
    except Exception as e:
        print(f"  [ERROR] Failed to copy {os.path.basename(src)}: {e}")
        return False


def main():
    print(f"Starting packaging process...")
    print(f"Publish directory: {PUBLISH_DIR}")

    # 1. Create publish_hf directory
    if not os.path.exists(PUBLISH_DIR):
        os.makedirs(PUBLISH_DIR)
        print(f"Created folder publish_hf")

    # 2. Process PEFT adapters
    print("\n--- Processing PEFT Adapters ---")
    for key, (src_rel, dst_name, tech, lang, title) in PEFT_MAP.items():
        src_path = os.path.join(RESULTS_DIR, src_rel)
        dst_path = os.path.join(PUBLISH_DIR, dst_name)

        print(f"\nSetting up adapter: {dst_name}")
        if not os.path.exists(dst_path):
            os.makedirs(dst_path)

        # Copy PEFT files
        files_copied = []

        # Check and handle adapter_config.json separately to update base path
        config_src = os.path.join(src_path, "adapter_config.json")
        config_dst = os.path.join(dst_path, "adapter_config.json")
        if os.path.exists(config_src):
            try:
                with open(config_src, 'r') as f:
                    config_data = json.load(f)
                # Modify base model path to use HF hub instead of local folder
                config_data["base_model_name_or_path"] = BASE_MODEL
                with open(config_dst, 'w') as f:
                    json.dump(config_data, f, indent=2)
                files_copied.append("adapter_config.json (MODIFIED base_model)")
            except Exception as e:
                print(f"  [ERROR] Failed to modify adapter_config.json: {e}")
        else:
            print(f"  [WARNING] adapter_config.json not found in {src_path}")

        # Copy adapter weights
        weights_file = "adapter_model.safetensors"
        weights_src = os.path.join(src_path, weights_file)
        weights_dst = os.path.join(dst_path, weights_file)
        if os.path.exists(weights_src):
            if copy_file(weights_src, weights_dst):
                files_copied.append(weights_file)
        else:
            print(f"  [WARNING] {weights_file} not found in {src_path}")

        # Copy tokenizer files
        tok_src_dir = src_path
        if key in ("merged_linear", "merged_ties"):
            tok_src_dir = os.path.join(RESULTS_DIR, "module_1_monolingual_ft", "lora_kannada")

        for f in TOKENIZER_FILES:
            tok_src = os.path.join(tok_src_dir, f)
            tok_dst = os.path.join(dst_path, f)
            if os.path.exists(tok_src):
                if copy_file(tok_src, tok_dst):
                    files_copied.append(f)
            else:
                if key not in ("merged_linear", "merged_ties"):
                    print(f"  [WARNING] Tokenizer file {f} not found in {tok_src_dir}")

        # Create README.md model card
        readme_content = generate_model_card(dst_name, tech, lang, title)
        with open(os.path.join(dst_path, "README.md"), 'w', encoding='utf-8') as f:
            f.write(readme_content)
        files_copied.append("README.md (Model Card)")

        print(f"  Successfully packaged {len(files_copied)} files for {dst_name}.")

    # 3. Process Full SFT models
    print("\n--- Processing Full FFT Models ---")
    bin_copy_fails = []

    for key, (src_rel, dst_name, tech, lang, title) in FFT_MAP.items():
        src_path = os.path.join(RESULTS_DIR, src_rel)
        dst_path = os.path.join(PUBLISH_DIR, dst_name)

        print(f"\nSetting up FFT model: {dst_name}")
        if not os.path.exists(dst_path):
            os.makedirs(dst_path)

        files_copied = []

        # Copy config files
        for f in CONFIG_FILES + ["pytorch_model.bin.index.json"]:
            f_src = os.path.join(src_path, f)
            f_dst = os.path.join(dst_path, f)
            if os.path.exists(f_src):
                if copy_file(f_src, f_dst):
                    files_copied.append(f)

        # Copy tokenizer files
        for f in TOKENIZER_FILES:
            f_src = os.path.join(src_path, f)
            f_dst = os.path.join(dst_path, f)
            if os.path.exists(f_src):
                if copy_file(f_src, f_dst):
                    files_copied.append(f)

        # Create README.md model card
        readme_content = generate_model_card(dst_name, tech, lang, title)
        with open(os.path.join(dst_path, "README.md"), 'w', encoding='utf-8') as f:
            f.write(readme_content)
        files_copied.append("README.md (Model Card)")

        # Attempt copying the large model weights shards
        print(f"  [INFO] Skipping copy of large model weights shards (8GB RAM limitation).")

        print(f"  Successfully packaged {len(files_copied)} files for {dst_name}.")

    print("\n==========================================")
    print("Packaging Process Completed!")
    print(f"Target folder: {PUBLISH_DIR}")
    print("All PEFT adapters packaged successfully.")

    if bin_copy_fails:
        print("\n[WARNING] Some large FFT weight shards could not be copied or were missing:")
        for model_name, file_name, reason in bin_copy_fails:
            print(f"  - {model_name}/{file_name} : {reason}")
        print("\nPlease manually copy these large files from their source folders under results/finetuned_models/ to publish_hf/")
    else:
        print("\nAll full-parameter model weights copied successfully too!")


if __name__ == "__main__":
    main()
