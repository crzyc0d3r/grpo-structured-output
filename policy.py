"""A tiny sampling policy plus the GRPO update rule, in numpy.

The "model" is deliberately minimal: an independent categorical
distribution over the vocabulary at each output slot (a tabular stand-in
for an autoregressive LLM). It is initialized to behave like a prompted
base model — usually structured, but prone to typing the amount as a
string, spelling out the currency, or prefacing the JSON with prose.

GRPO (Group Relative Policy Optimization) then trains it exactly the way
the real thing works:

  1. sample a GROUP of G completions for the same prompt,
  2. score each with the reward function,
  3. normalize rewards WITHIN the group -> advantages
     (no learned critic needed — the group mean is the baseline),
  4. push up the log-prob of above-average completions,
  5. keep a KL penalty to the frozen reference policy so the model does
     not drift into reward-hacking degeneracy.
"""

import numpy as np

from vocab import END, IDEAL_SEQUENCE, MAX_LEN, TOKEN_TO_ID, VOCAB_SIZE


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class PositionalPolicy:
    """Categorical distribution over tokens at each of MAX_LEN slots."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        logits = 0.25 * rng.normal(size=(MAX_LEN, VOCAB_SIZE))

        # "Pretraining": bias strongly toward the right skeleton (so a
        # useful fraction of samples parses and the reward has signal),
        # but make the classic mistakes exactly as likely as the right
        # choices — this is what prompting alone cannot fix.
        for t, tok in enumerate(IDEAL_SEQUENCE):
            logits[t, TOKEN_TO_ID[tok]] += 5.0
        amount_pos = IDEAL_SEQUENCE.index("<amount:number>")
        currency_pos = IDEAL_SEQUENCE.index("<currency>")
        logits[amount_pos, TOKEN_TO_ID["<amount:string>"]] += 5.0
        logits[currency_pos, TOKEN_TO_ID["<currency:word>"]] += 5.0
        logits[0, TOKEN_TO_ID["<note>"]] += 2.0  # sometimes rambles first
        # Pad positions after the ideal sequence should mostly stop.
        for t in range(len(IDEAL_SEQUENCE), MAX_LEN):
            logits[t, TOKEN_TO_ID[END]] += 5.0

        self.logits = logits

    def sample(self, rng):
        """Sample one completion; returns a list of token ids (END excluded)."""
        seq = []
        for t in range(MAX_LEN):
            p = softmax(self.logits[t])
            tok = int(rng.choice(VOCAB_SIZE, p=p))
            if tok == TOKEN_TO_ID[END]:
                break
            seq.append(tok)
        return seq


class GRPOTrainer:
    def __init__(self, policy, group_size=8, lr=0.3, kl_coef=0.02, seed=0):
        self.policy = policy
        self.group_size = group_size
        self.lr = lr
        self.kl_coef = kl_coef
        self.rng = np.random.default_rng(seed)
        # Frozen reference policy for the KL penalty (as in RLHF/GRPO).
        self.ref_logits = policy.logits.copy()

    def step(self, score_fn):
        """One GRPO iteration. ``score_fn(seq) -> reward`` defines the task."""
        G = self.group_size
        seqs = [self.policy.sample(self.rng) for _ in range(G)]
        rewards = np.array([score_fn(seq) for seq in seqs], dtype=np.float64)

        # Group-relative advantages: compare the model's own outputs
        # against each other instead of against a learned critic.
        adv = rewards - rewards.mean()
        std = rewards.std()
        if std > 1e-8:
            adv = adv / std

        grad = np.zeros_like(self.policy.logits)
        end_id = TOKEN_TO_ID[END]
        for seq, a in zip(seqs, adv):
            if a == 0.0:
                continue
            steps = list(enumerate(seq))
            if len(seq) < MAX_LEN:  # the END token was an action too
                steps.append((len(seq), end_id))
            for t, tok in steps:
                p = softmax(self.policy.logits[t])
                onehot = np.zeros(VOCAB_SIZE)
                onehot[tok] = 1.0
                # ascent direction of a * log pi(tok | slot t)
                grad[t] += a * (onehot - p)
        grad /= G

        # KL(pi || pi_ref) penalty, per slot.
        p = softmax(self.policy.logits)
        logp = np.log(p + 1e-12)
        logq = np.log(softmax(self.ref_logits) + 1e-12)
        kl_per_slot = (p * (logp - logq)).sum(axis=-1, keepdims=True)
        dkl = p * ((logp - logq) - kl_per_slot)

        self.policy.logits += self.lr * (grad - self.kl_coef * dkl)

        return {
            "mean_reward": float(rewards.mean()),
            "frac_valid": float((rewards == 1.0).mean()),
            "kl_to_ref": float(kl_per_slot.sum()),
        }
