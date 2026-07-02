"""Train the toy policy with GRPO against the JSON-schema reward.

Usage:
    python train.py [--iters 400] [--group-size 8] [--seed 0] [--plot]
"""

import argparse

import numpy as np

from policy import GRPOTrainer, PositionalPolicy
from reward import reward, validate
from vocab import detokenize

# The "dataset": prompts only, no labels. GRPO never needs gold outputs —
# the model writes its own completions and the reward function grades them.
INVOICES = [
    {"vendor": "Acme Corp", "date": "2026-03-14", "amount": 142.5,
     "currency": "USD", "currency_word": "US dollars"},
    {"vendor": "Globex Logistics", "date": "2026-01-30", "amount": 980.0,
     "currency": "EUR", "currency_word": "euros"},
    {"vendor": "Initech Ltd", "date": "2025-11-02", "amount": 75.25,
     "currency": "GBP", "currency_word": "pounds sterling"},
    {"vendor": "Umbrella Supplies", "date": "2026-05-19", "amount": 12000.0,
     "currency": "INR", "currency_word": "rupees"},
]


def evaluate(policy, n_samples=400, seed=1234):
    """Schema-valid and parse rates over held-out sampling."""
    rng = np.random.default_rng(seed)
    valid = parsed = 0
    for i in range(n_samples):
        record = INVOICES[i % len(INVOICES)]
        text = detokenize(policy.sample(rng), record)
        r = reward(text)
        valid += r == 1.0
        parsed += r >= 0.5
    return valid / n_samples, parsed / n_samples


def show_samples(policy, n=3, seed=7):
    rng = np.random.default_rng(seed)
    for i in range(n):
        record = INVOICES[i % len(INVOICES)]
        text = detokenize(policy.sample(rng), record)
        print(f"  reward={reward(text):.1f}  {text}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", action="store_true", help="save reward_curve.png")
    args = parser.parse_args()

    policy = PositionalPolicy(seed=args.seed)
    trainer = GRPOTrainer(policy, group_size=args.group_size, seed=args.seed)

    base_valid, base_parsed = evaluate(policy)
    print("Base policy samples (the prompted-model failure modes):")
    show_samples(policy)
    print(f"\nBaseline: schema-valid {base_valid:.0%}, parses {base_parsed:.0%}\n")

    rng = np.random.default_rng(args.seed + 1)
    history = []
    print(f"{'iter':>5} {'mean_reward':>12} {'valid_in_group':>15} {'KL_to_ref':>10}")
    for it in range(1, args.iters + 1):
        record = INVOICES[int(rng.integers(len(INVOICES)))]
        stats = trainer.step(lambda seq: reward(detokenize(seq, record)))
        history.append(stats["mean_reward"])
        if it % 50 == 0 or it == 1:
            print(f"{it:>5} {stats['mean_reward']:>12.3f} "
                  f"{stats['frac_valid']:>14.0%} {stats['kl_to_ref']:>10.3f}")

    final_valid, final_parsed = evaluate(policy)
    print("\nTrained policy samples:")
    show_samples(policy)
    print(f"\n{'':<12}{'schema-valid':>14}{'parses':>10}")
    print(f"{'base':<12}{base_valid:>13.0%}{base_parsed:>10.0%}")
    print(f"{'after GRPO':<12}{final_valid:>13.0%}{final_parsed:>10.0%}")

    # Sanity check the validator itself on a known-good object.
    assert validate({"vendor": "x", "date": "2026-01-01",
                     "amount": 1.0, "currency": "USD"}) == []

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        window = 20
        smoothed = np.convolve(history, np.ones(window) / window, mode="valid")
        plt.figure(figsize=(7, 4))
        plt.plot(history, alpha=0.3, label="per-iteration group mean")
        plt.plot(range(window - 1, len(history)), smoothed,
                 label=f"{window}-step moving average")
        plt.xlabel("GRPO iteration")
        plt.ylabel("mean group reward")
        plt.title("GRPO against the JSON-schema reward")
        plt.legend()
        plt.tight_layout()
        plt.savefig("reward_curve.png", dpi=120)
        print("\nSaved reward_curve.png")


if __name__ == "__main__":
    main()
