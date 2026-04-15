# 🕵️ Detective — State-Tracking LLM via SFT

A research project demonstrating how fine-tuning an LLM with a **structured, forward-looking state object** enables it to maintain long-term context, track clues, and correctly resolve goals — even when the conversation is flooded with unrelated distractors.

---

## 💡 Motivation

Standard LLMs rely on the raw conversation history to maintain context. This approach is noisy, token-expensive, and brittle — especially when users go off-topic mid-session.

This project tests a different idea: **what if the model maintained a compact, JSON-encoded state object**, passed alongside every user query? The state is not a passive information log — it is *forward-looking*, capturing:

- The **long-term goal** of the conversation
- A **knowledge graph** of accumulated evidence
- The **current interaction mode** (investigation vs. casual chitchat)
- An **action plan** for how the model should respond *next*

The model is trained to: **(1) update the state** based on the new user turn, then **(2) produce a response** conditioned on that updated state — all in a single forward pass.

---

## 🧪 The Detective Scenario

To demonstrate this concretely, the project simulates detective mystery games:

1. A user opens a case and begins investigating a crime scene.
2. Mid-conversation, the user sends **40–50 off-topic messages** (pizza, weather, cats, etc.).
3. A critical **clue** is hidden at a random depth inside those distractors.
4. At the end, the user asks: *"Who committed the crime?"*

A standard chatbot (with no history) would fail. A model trained with state-tracking can **remember the clue** and correctly name the suspect — because the state object persisted the clue through all the noise.

---

## 🗂️ Repository Structure

```
detective/
│
├── 📁 Data Generation Pipeline
│   ├── generate_cases.py         # Step 1: Generate 50 base mystery cases (suspects, locations, clues)
│   ├── modify_case_bank.py       # Step 2: Enrich cases with LLM-generated crime narratives & clue details
│   ├── generate_raw_games.py     # Step 3: Simulate full multi-turn detective games with distractors
│   ├── create_sft_pairs.py       # Step 4: Convert games into (X, Y) SFT training pairs
│   ├── clean_sft_pairs.py        # Step 5: Remove/strip non-ASCII artifacts from training data
│   └── analyze_data.py           # Utility: Analyze sequence lengths and token statistics
│
├── 📁 Training
│   └── train_sft.py              # QLoRA fine-tuning of Qwen3-8B on the SFT dataset
│
├── 📁 Inference & Evaluation
│   ├── inference_sft_model.py    # Single-turn inference demo with the fine-tuned model
│   └── test_game.py              # Full game evaluation: runs a model through all turns of a game
│
├── 📁 Data & Config
│   ├── model_state.json          # Blueprint/initial empty state object
│   ├── enriched_cases.json       # LLM-enriched case bank (50 cases)
│   └── prompt.txt                # Original research prompt / project notes
│
└── 📁 Generated Data (not tracked in git)
    ├── raw_games.json            # ~500 simulated detective games (~32MB)
    ├── sft_pairs.json            # Raw (X, Y) training pairs (~40MB)
    └── clean_sft_pairs.json      # Cleaned training pairs (~40MB)
```

---

## 🔄 Pipeline Overview

```
generate_cases.py
       │
       ▼
  case_bank.json
       │
       ▼
modify_case_bank.py  (Qwen2.5-32B-AWQ via vLLM)
       │
       ▼
 enriched_cases.json
       │
       ▼
generate_raw_games.py  (Qwen2.5-32B-AWQ via vLLM)
       │
       ▼
   raw_games.json
       │
       ▼
 create_sft_pairs.py
       │
       ▼
   sft_pairs.json
       │
       ▼
  clean_sft_pairs.py
       │
       ▼
 clean_sft_pairs.json
       │
       ▼
    train_sft.py  (Qwen3-8B + QLoRA)
       │
       ▼
 qwen-state-tracker-finetuned/
```

---

## 🧠 The State Object

Each conversation turn feeds the model a compact JSON state:

```json
{
  "global_objective": {
    "status": "active",
    "ultimate_goal": "the theft of the ancient Scriptorium Codex"
  },
  "knowledge_graph": {
    "clues_collected": ["Purple Ink"],
    "suspects_identified": ["Prof. Plum"],
    "locations_analyzed": ["Billiard Room"]
  },
  "interaction_state": {
    "current_mode": "investigation",
    "user_sentiment": "neutral"
  },
  "forward_looking_plan": {
    "immediate_next_step": "Analyze clue and connect to suspect",
    "guidance_for_response": "Confirm the discovery; state the logical connection."
  }
}
```

The model is trained to emit an **updated state** before its response, using custom special tokens:

```
<|user_start|> ... <|user_end|>
<|state_start|> { previous state } <|state_end|>

→ model outputs →

<|state_start|> { updated state } <|state_start|>
<|agent_start|> { response } <|agent_end|>
```

---

## ⚙️ Setup & Requirements

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (≥ 24GB VRAM recommended for generation; ≥ 16GB for training)
- [vLLM](https://github.com/vllm-project/vllm) (for data generation with `Qwen2.5-32B-AWQ`)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [PEFT](https://github.com/huggingface/peft) (LoRA / QLoRA)
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes)

### Install

```bash
pip install torch transformers peft bitsandbytes datasets vllm wandb pandas
```

---

## 🚀 Running the Pipeline

### Step 1: Generate Base Cases

```bash
python generate_cases.py
# → case_bank.json
```

### Step 2: Enrich Cases with LLM

```bash
python modify_case_bank.py
# → enriched_cases.json
# Requires: Qwen/Qwen2.5-32B-Instruct-AWQ via vLLM
```

### Step 3: Simulate Detective Games

```bash
python generate_raw_games.py
# → raw_games.json (~500 games, ~32MB)
# Requires: Qwen/Qwen2.5-32B-Instruct-AWQ via vLLM
```

### Step 4: Create SFT Training Pairs

```bash
python create_sft_pairs.py
# → sft_pairs.json
```

### Step 5: Clean the Data

```bash
python clean_sft_pairs.py
# → clean_sft_pairs.json
```

### Step 6: Train the Model

```bash
python train_sft.py
# Fine-tunes Qwen/Qwen3-8B with QLoRA (r=256, alpha=512)
# → qwen-state-tracker-finetuned/
```

### Step 7: Evaluate

```bash
# Single-turn inference demo
python inference_sft_model.py

# Full game evaluation (runs all turns)
python test_game.py
```

---

## 🏋️ Training Details

| Parameter | Value |
|-----------|-------|
| Base Model | `Qwen/Qwen3-8B` |
| Method | QLoRA (4-bit NF4 + double quant) |
| LoRA Rank | 256 |
| LoRA Alpha | 512 |
| Target Modules | All linear layers |
| Saved Modules | `embed_tokens`, `lm_head` |
| Learning Rate | 2e-5 |
| Epochs | 3 |
| Batch Size | 1 + 8 grad accum steps |
| Optimizer | `adamw_bnb_8bit` |
| Mixed Precision | bfloat16 |

---

## 📊 Dataset Stats

| Dataset | Approximate Size |
|---------|-----------------|
| Base cases | 50 mysteries |
| Simulated games | 500 games |
| SFT pairs | ~25,000 (X, Y) pairs |
| Distractors per game | 40–50 turns |
| Clue injection depth | Random (turn 3–8 from start) |

---

## 🔮 Key Research Question

> **Can a model fine-tuned to maintain a structured state object reliably recall information buried under 40–50 unrelated conversational turns — using only the current query and the state as input (no conversation history)?**

The `needle_depth` field in `raw_games.json` records exactly how deep the clue was buried, enabling quantitative evaluation of state recall as a function of distractor depth.

---

## 📝 Notes

- The `qwen-state-tracker-finetuned/` checkpoint directory is **excluded from git** (model weights are large). Download or train your own.
- Large data files (`raw_games.json`, `sft_pairs.json`, `clean_sft_pairs.json`) are also excluded from git via `.gitignore`.
- WandB logging is enabled by default in `train_sft.py` — set your own API key or remove the `wandb.login()` call.
