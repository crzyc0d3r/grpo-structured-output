# grpo-structured-output

A CPU-only, numpy-sized demonstration of **GRPO (Group Relative Policy Optimization)** training a generative policy to emit **reliable, schema-valid JSON** — the same recipe used to fine-tune real LLMs for structured extraction, shrunk to something that runs in seconds with no GPU and no API key.

## Why

A language model has no built-in concept of a parser. It predicts plausible continuations, and "amount typed as a string", "currency spelled out in words", or "a friendly sentence in front of the JSON" are all perfectly plausible. Prompting and few-shot examples push the failure rate down, then stall — because supervised objectives reward output that *looks like* valid JSON token-by-token, not output that *is* valid under a schema.

GRPO (popularized by DeepSeek-R1) attacks the objective directly. If you can define correctness in code, you do not need labels at all:

1. For each prompt, sample a **group** of G candidate completions.
2. Score every one with a **reward function you write**.
3. Normalize rewards **within the group** — the group mean is the baseline, so no learned critic is needed (this is the key difference from PPO).
4. Reinforce completions that beat their own group's average, with a **KL penalty to a frozen reference policy** to prevent degenerate drift.

The reward here is deliberately tiered, and the middle tier is load-bearing:

| Output | Reward |
|---|---|
| does not parse as JSON | 0.0 |
| parses, but violates the schema (wrong type, bad enum, missing field) | 0.5 |
| parses and matches the schema | 1.0 |

Without the 0.5 step, structurally valid JSON with one wrong field type would score the same as garbage, and training would lose the signal that structure is progress. The dataset is prompts only — the model writes its own completions and the reward grades them.

The "model" is a tabular positional policy over a tiny token vocabulary (a stand-in for an autoregressive LLM), initialized to behave like a prompted base model: usually structured, but typing the amount as a string half the time, spelling out the currency, and occasionally prefacing the JSON with prose. Training takes schema-valid rate from roughly ~10% to ~95%+ while parse rate goes to ~100%.

## Code map

| File | Responsibility |
|---|---|
| `vocab.py` | Token vocabulary (structural tokens, value placeholders, and the classic failure-mode tokens) + `detokenize` that renders token sequences into the text an LLM would emit. |
| `reward.py` | The entire task definition: `json.loads` + a small stdlib schema validator (required fields, types, ISO date regex, currency enum) feeding the 0.0 / 0.5 / 1.0 tiers. |
| `policy.py` | `PositionalPolicy` (sampling + biased init) and `GRPOTrainer` (group sampling, group-normalized advantages, log-prob gradient, KL-to-reference penalty). |
| `train.py` | Prompt dataset (invoices, no labels), baseline eval, training loop with logging, before/after comparison, sample outputs, optional reward curve plot. |

## Architecture

```mermaid
flowchart LR
    P["Prompt<br/>(invoice record)"] --> S["Sample group of G completions<br/>PositionalPolicy"]
    S --> D["detokenize<br/>vocab.py"]
    D --> R["Reward function<br/>parse + schema check<br/>0.0 / 0.5 / 1.0"]
    R --> N["Group-relative advantages<br/>(reward - group mean) / std"]
    N --> U["Policy-gradient update<br/>+ KL penalty to frozen reference"]
    U -->|new logits| S
    U --> L["Logs: mean reward,<br/>valid fraction, KL"]
```

## Run

```bash
pip install -r requirements.txt
python train.py                 # 400 iterations, prints before/after table
python train.py --plot          # also saves reward_curve.png
python train.py --iters 800 --group-size 16 --seed 3
```

Sample output shape:

```
Base policy samples (the prompted-model failure modes):
  reward=0.5  { "vendor": "Acme Corp" , "date": "2026-03-14" , "amount": "142.5" , "currency": "USD" }
  reward=0.0  Sure! Here is the JSON you asked for: { "vendor": ... }
  ...
              schema-valid    parses
base                   9%       31%
after GRPO            97%      100%
```

## Scaling this up for real

The exact same loop — reward function, prompts-only dataset, group size, weight syncing between rollout and trainer — is what production GRPO services run on real models and GPUs. Upstream references:

- [DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1) — the paper/models that popularized reward-function-only training (GRPO comes from [DeepSeekMath](https://arxiv.org/abs/2402.03300)).
- [Fireworks AI cookbook](https://github.com/fw-ai/cookbook) and their Reinforcement Fine-Tuning docs — managed GRPO loops where you supply the reward function in Python.
- [Hugging Face TRL `GRPOTrainer`](https://github.com/huggingface/trl) — open-source GRPO on your own hardware.

If a provider API is involved, configure credentials via placeholder environment variables (e.g. `FIREWORKS_API_KEY=...`) — nothing in this repo needs one.
