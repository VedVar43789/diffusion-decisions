"""Convert noise level t to signal-to-noise ratio (SNR) for each of our setups.

t is NOT comparable across models. All three use the same interpolation
    z_t = t * x + (1 - t) * s * eps,   eps ~ N(0, I),   t = 0 noise, t = 1 clean,
but the clean data x and the noise scale s differ:

    setup     clean x per token                         s     source
    toy       one-hot, V dims                           1.0   notebooks/preliminary/01_toy_decision_time
    FLM       one-hot, V dims (V = vocab size)          1.0   external/FLM/algo.py corrupt_continuous
    ELF       T5 encoder output / 0.2, 512 dims         2.0   external/ELF/src/utils/sampling_utils.add_noise

Definition used here (per coordinate, the usual diffusion SNR):

    SNR(t) = t^2 * P / ((1 - t)^2 * s^2),   P = E[x_i^2], the mean squared clean value per coordinate

    toy / FLM:  P = 1 / V          (one coordinate is 1, the rest are 0)
    ELF:        P measured on the vectors we actually feed (about 0.62 for packed
                templates, 0.75 for OpenWebText; not 1, even after dividing by 0.2)

We also give the per-token SNR = dims * SNR(t) = t^2 E||x||^2 / ((1 - t)^2 s^2).
For one-hot data this is (t / (1 - t))^2 for every V, which is the quantity in the
toy formula (decision near t / (1 - t) = sqrt(2 ln V), i.e. per-token SNR = 2 ln V).
Always say which one a plot uses. The notebooks plot the per-coordinate SNR.

FLM time: FLM conditions its network on, and reports, a reparameterized time
tau = alpha(t), the probability that argmax(x_t) is the true token for a one-hot x
(external/FLM/utils.py compute_alpha_exact). Convert FLM tau to t with
flm_tau_to_t before computing SNR.

Only numpy is needed, so this works in both the main and the ELF environment.
"""
import math

import numpy as np

ELF_DIM = 512
ELF_NOISE_SCALE = 2.0
ELF_POWER_TEMPLATES = 0.623   # E[x_i^2], packed templates_k4, measured with ELFRunner
ELF_POWER_OWT = 0.750         # E[x_i^2], 4 OpenWebText training rows

FLM_VOCAB = {"lm1b": 30522, "owt": 50257}   # bert-base-uncased, GPT-2


def snr(t, power, noise_scale=1.0):
    """Per-coordinate SNR for z = t x + (1 - t) s eps. t can be a number or array, 0 < t < 1."""
    t = np.asarray(t, dtype=float)
    return t ** 2 * power / ((1 - t) ** 2 * noise_scale ** 2)


def t_from_snr(value, power, noise_scale=1.0):
    """Inverse of snr: the t that gives this per-coordinate SNR."""
    r = np.sqrt(np.asarray(value, dtype=float) / power) * noise_scale   # = t / (1 - t)
    return r / (1 + r)


def snr_toy(t, V):
    """Toy single one-hot token over V words (Notebook 01)."""
    return snr(t, power=1.0 / V, noise_scale=1.0)


def snr_flm(t, V=FLM_VOCAB["lm1b"]):
    """FLM: one-hot over the tokenizer vocab, unit noise. t is the interpolation t, not FLM tau."""
    return snr(t, power=1.0 / V, noise_scale=1.0)


def snr_elf(t, power=ELF_POWER_TEMPLATES):
    """ELF: x = T5 output / 0.2, noise scale 2.0. Pass the measured power of your inputs."""
    return snr(t, power=power, noise_scale=ELF_NOISE_SCALE)


def per_token(snr_value, dims):
    """Per-token SNR (summed over coordinates): dims * per-coordinate SNR."""
    return np.asarray(snr_value) * dims


def _phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2.0)))


def flm_alpha(t, V, n_gh=100):
    """FLM tau as a function of t: P(argmax x_t = true token) = E_z[Phi(z + t/(1-t))^(V-1)].

    Same Gauss-Hermite formula as FLM compute_alpha_exact (is_diffusion=False).
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    m = t / np.maximum(1.0 - t, 1e-12)
    x, w = np.polynomial.hermite.hermgauss(n_gh)
    z, w = math.sqrt(2.0) * x, w / math.sqrt(math.pi)
    log_cdf = np.log(np.clip(_phi(z[None, :] + m[:, None]), 1e-300, 1.0))
    return np.exp((V - 1) * log_cdf) @ w


def flm_tau_to_t(tau, V, n_points=4000):
    """Invert flm_alpha numerically: FLM reported time tau -> interpolation t."""
    grid = np.linspace(0.0, 0.999, n_points)
    alpha = np.maximum.accumulate(flm_alpha(grid, V))   # monotone for np.interp
    return np.interp(np.asarray(tau, dtype=float), alpha, grid)


if __name__ == "__main__":
    # Same t, very different SNR: why t cannot be compared across models.
    ts = np.array([0.3, 0.5, 0.7, 0.9])
    print("t:              ", ts)
    print("toy V=2000:     ", np.round(snr_toy(ts, 2000), 5))
    print("FLM LM1B:       ", np.round(snr_flm(ts), 6))
    print("ELF templates:  ", np.round(snr_elf(ts), 4))
    # toy decision times from Notebook 01 (90% top-1), as SNR
    for V, t_dec in [(4, 0.71), (27, 0.78), (256, 0.81), (2000, 0.83)]:
        s = snr_toy(t_dec, V)
        print(f"toy V={V:5d}: decided at t={t_dec}  per-coord SNR={s:.2e}  per-token SNR={per_token(s, V):.1f}"
              f"  (2 ln V = {2 * math.log(V):.1f})")
    print("FLM tau=0.5 -> t =", np.round(flm_tau_to_t(0.5, FLM_VOCAB['lm1b']), 3))
