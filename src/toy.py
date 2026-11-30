"""Toy decision-time model: a single one-hot token with the exact softmax denoiser.

Noise follows FLM: x_t = (1 - t) * noise + t * onehot, with t=0 noise and t=1 clean.
Used by notebooks/01_toy_decision_time.ipynb.
"""
import numpy as np


def noisy_tokens(V, t, n, rng):
    """Return n noisy copies of a one-hot token (true word is index 0) at time t."""
    noise = rng.standard_normal((n, V))
    clean = np.zeros((n, V))
    clean[:, 0] = 1.0
    return (1 - t) * noise + t * clean


def exact_denoiser(x, t):
    """Exact posterior p(k | x_t), proportional to exp(t * x_t[k] / (1 - t)^2)."""
    scores = t * x / (1 - t) ** 2
    scores = scores - scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    return p / p.sum(axis=1, keepdims=True)


def first_crossing(t_grid, curve, level):
    """First t in t_grid where curve reaches level, or nan if it never does."""
    idx = np.argmax(curve >= level)
    return t_grid[idx] if curve[idx] >= level else np.nan


def predicted_t(V):
    """Predicted decision time c / (1 + c) with c = sqrt(2 ln V)."""
    c = np.sqrt(2 * np.log(V))
    return c / (1 + c)
