# Value-Guided Token-Level Decoding for LLMs

A **critic-guided decoding** framework that uses trained value functions to steer language model generation at the **token level**. Instead of waiting until the end of a sequence to evaluate quality, this approach provides fine-grained credit assignment by scoring each candidate token during generation.

## 🎯 What This Project Does

Traditional LLM decoding relies solely on the language model's probability distribution. This project augments that with a **learned value function** (critic) that predicts the expected reward for each candidate token, enabling:

- **Better reasoning**: Guide models toward correct solutions in math/logic tasks
- **Controlled generation**: Steer outputs toward desired behaviors without retraining
- **Fine-grained credit**: Know which tokens contribute to good/bad outcomes

```
Standard Decoding:     P(next_token | context)
Value-Guided Decoding: P(next_token | context) + λ × V(context + next_token)
```

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Token-Level Value Guidance** | Score every candidate token with a trained critic |
| **KV-Cache Optimization** | Efficient inference using cached key-value states |
| **Multiple Decoding Modes** | Greedy, sampling, or hybrid (entropy-adaptive) |
| **Confidence Detection** | Automatically detect when the LM is confident and skip critic |
| **HuggingFace Integration** | Works with any causal LM + TRL value head |

---

## 🔬 How It Works

### The Algorithm

At each decoding step:

1. **Get LM Logits**: Run the actor (base LM) to get `log P(token | prefix)`
2. **Shortlist Candidates**: Keep top-K tokens by probability (nucleus/top-p optional)
3. **Score with Critic**: For each candidate, compute `V(prefix + candidate)`
4. **Combine Scores**: `combined = log_prob + λ × normalized_value`
5. **Select Token**: Pick based on mode (greedy/sample/hybrid)

```
┌─────────────────────────────────────────────────────────────────┐
│                        Decoding Step                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Prefix: "What is 2+2? Let me think..."                       │
│                                                                 │
│   ┌─────────────┐     ┌──────────────┐     ┌────────────────┐  │
│   │   Actor LM  │────▶│  Shortlist   │────▶│   Critic LM    │  │
│   │  (Policy)   │     │   Top-K=32   │     │ (Value Head)   │  │
│   └─────────────┘     └──────────────┘     └────────────────┘  │
│          │                   │                     │            │
│          ▼                   ▼                     ▼            │
│   log P(token)          Candidates           V(prefix+tok)     │
│                                                                 │
│   ┌─────────────────────────────────────────────────────────┐  │
│   │         Combined = log_prob + λ × zscore(value)          │  │
│   └─────────────────────────────────────────────────────────┘  │
│                              │                                  │
│                              ▼                                  │
│                    Pick: "4" (highest combined)                │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Decoding Modes

| Mode | Description | When to Use |
|------|-------------|-------------|
| `greedy` | Always pick highest combined score | Deterministic, best for evaluation |
| `sample` | Sample from combined distribution | Creative tasks, diversity |
| `hybrid` | Greedy when LM confident, sample otherwise | Best of both worlds |

### Confidence Detection (Hybrid Mode)

The hybrid mode uses **normalized entropy** to detect when the LM is already confident:

```python
H_norm = -Σ(p * log(p)) / log(vocab_size)

if H_norm < threshold:  # LM is confident
    → Use greedy (trust the LM)
else:
    → Use critic-guided sampling
```

---

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/goal-conditioned-value-learning.git
cd goal-conditioned-value-learning

# Install dependencies
pip install torch transformers trl datasets
```

### Requirements
- Python 3.8+
- PyTorch 2.0+
- Transformers 4.35+
- TRL 0.7+

---

## 🚀 Usage

### Basic Example

```python
from main import main

# Run inference on a math problem
result = main(
    prompt="What is 15% of 80?",
    lambda_val=1.2,          # Value weight (higher = more critic influence)
    file_path="output.txt"   # Save results here
)
```

### Full Configuration

```python
from main import decode_loop
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from transformers import AutoModelForSequenceClassification
import torch

# Load models
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
actor = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# Load critic (value model trained on your task)
cfg = AutoConfig.from_pretrained("your-critic-model")
cfg.num_labels = 1
cfg.problem_type = "regression"
critic = AutoModelForSequenceClassification.from_pretrained(
    "your-critic-model",
    config=cfg,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# Generate with value guidance
result = decode_loop(
    actor=actor,
    critic=critic,
    tokenizer=tokenizer,
    user_prompt="Solve: If a train travels at 60 mph for 2.5 hours, how far does it go?",
    max_new_tokens=512,
    top_k=256,              # Candidates to score
    top_p=1.0,              # Nucleus sampling threshold
    lambda_val=1.2,         # Value weight
    mode="hybrid",          # greedy | sample | hybrid
    temperature=0.8,        # Sampling temperature
    device="cuda",
)
```

---

## 🏗️ Code Architecture

### Main Components

| File | Purpose |
|------|---------|
| `main.py` | Core decoding loop and entry point |
| `inferencing/scripts/greedy_decoding.py` | Batch inference on datasets (GSM8K) |

### Key Functions in `main.py`

```python
# Core decoding loop
decode_loop(actor, critic, tokenizer, prompt, ...)

# Get value scores for candidate tokens (KV-cache optimized)
critic_signal_for_candidates(critic, prefix_ids, cand_token_ids, ...)

# Filter tokens by probability (top-k + top-p)
shortlist_from_logits(logits, top_k, top_p, eos_token_id)

# Detect if LM is confident (multiple methods available)
lm_is_confident(logits, method="entropy_norm", ...)

# Hybrid token selection
pick_next_token_margin(cand_ids, combined, base_logp, ...)
```

### Value Normalization

The critic values are normalized before combining with log-probs:

| Method | Formula | Effect |
|--------|---------|--------|
| `z` | `(v - mean) / std` | Center around 0, unit variance |
| `minmax` | `(v - min) / (max - min)` | Scale to [0, 1] |
| `rank` | `rank(v) / (K-1) - 0.5` | Rank-based, outlier robust |
| `none` | `v` | Raw values |

---

## ⚙️ Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lambda_val` | 0.07 | Weight of value signal (higher = more critic influence) |
| `top_k` | 256 | Number of candidate tokens to score |
| `top_p` | 1.0 | Nucleus sampling threshold |
| `temperature` | 0.8 | Sampling temperature |
| `mode` | "hybrid" | Decoding mode: greedy, sample, or hybrid |
| `max_new_tokens` | 512 | Maximum tokens to generate |

### Hybrid Mode Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `hybrid_tau` | 4 | Entropy threshold for confidence |
| `hybrid_top_m` | 8 | Candidates to consider when sampling |
| `hybrid_min_candidates` | 2 | Minimum candidates in restricted set |

---

## 📊 Use Cases

### 1. Math Reasoning (GSM8K)
Use a critic trained on correct math solutions to guide the model toward valid reasoning chains.

### 2. Code Generation
Train a critic on code quality metrics and guide generation toward well-structured, bug-free code.

### 3. Safety/Alignment
Use a reward model as the critic to steer away from harmful outputs at inference time.

---

## 🔗 Related Work

- **RLHF**: This is a test-time alternative to RLHF fine-tuning
- **Best-of-N**: More efficient (token-level vs sequence-level)
- **Controlled Decoding**: Value-based guidance for language models

---

## 📄 License

MIT License

---

## 🤝 Contributing

Contributions welcome! Please open an issue or PR.
