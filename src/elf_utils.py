"""Small helpers to run pretrained ELF (PyTorch port) for noise-and-recover.

Needs the ELF environment (.venv-elf) and the repo cloned at external/ELF
(branch pytorch_elf). Everything here mirrors the repo code:

- clean vector:  x = T5_encoder(ids) / 0.2              (utils/encoder_utils.py)
- noise:         z = t * x + (1 - t) * 2.0 * noise      (utils/sampling_utils.add_noise)
- denoise:       x_hat = model([z, 0], t, sc_scale=3)   (sampling_utils._forward_sample_self_cond)
- decode:        logits = model([x_hat, 0], t=1, decoder_step_active=True)
                                                         (utils/generation_utils._dlm_decode_batch)
t = 0 is pure noise, t = 1 is clean.
"""
import os
import sys

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELF_SRC = os.path.join(ROOT, "external", "ELF", "src")
if ELF_SRC not in sys.path:
    sys.path.insert(0, ELF_SRC)

from modules.model import ELF_models  # noqa: E402
from modules.t5_encoder import get_encoder  # noqa: E402
from utils.checkpoint_utils import _download_hf_checkpoint, _restore_checkpoint  # noqa: E402

CONFIG_PATH = os.path.join(ELF_SRC, "configs", "training_configs", "train_owt_ELF-B.yml")
CHECKPOINT = "embedded-language-flows/ELF-B-owt-torch"


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ELFRunner:
    """Loads T5 encoder + ELF-B once and exposes encode / add_noise / denoise / decode."""

    def __init__(self, device=None, checkpoint=CHECKPOINT):
        from transformers import AutoTokenizer

        self.device = device or pick_device()
        with open(CONFIG_PATH) as f:
            self.cfg = yaml.safe_load(f)
        self.latent_std = self.cfg["latent_std"]            # 0.2
        self.latent_mean = self.cfg["latent_mean"]          # 0.0
        self.noise_scale = self.cfg["denoiser_noise_scale"]  # 2.0

        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg["encoder_model_name"])
        enc_cfg, self.encoder = get_encoder(self.cfg["encoder_model_name"], torch.float32)
        self.encoder = self.encoder.to(self.device).eval()
        self.dim = enc_cfg.d_model  # 512

        # EMA weights are what eval.py uses for sampling.
        ckpt = _restore_checkpoint(_download_hf_checkpoint(checkpoint))
        self.state_dict = ckpt.get("ema_params1", ckpt["params"])
        del ckpt
        self._models = {}

    def model(self, seq_len=1024):
        """ELF-B for a given sequence length.

        The RoPE table has exactly `max_length` rows and is not sliced in forward,
        so a shorter sequence needs a model built with that length. Positions 0..S-1
        get the same rotations as in the 1024 model, and RoPE buffers are not saved
        in the checkpoint, so the same weights load into any length.
        """
        if seq_len not in self._models:
            c = self.cfg
            m = ELF_models[c["model"]](
                text_encoder_dim=self.dim, max_length=seq_len,
                num_time_tokens=c["num_time_tokens"],
                num_self_cond_cfg_tokens=c["num_self_cond_cfg_tokens"],
                num_model_mode_tokens=c["num_model_mode_tokens"],
                bottleneck_dim=c["bottleneck_dim"],
                vocab_size=self.tokenizer.vocab_size,
            )
            m.load_state_dict(self.state_dict)
            self._models[seq_len] = m.to(self.device).eval()
        return self._models[seq_len]

    @torch.no_grad()
    def encode(self, ids, valid=None):
        """Token ids (B, S) -> normalized clean vectors x (B, S, 512).

        valid: optional (B, S) 0/1 mask of real (non-pad) tokens. As in training
        (utils/encoder_utils.build_self_attn_cond_masks), every position, pads
        included, attends only to the real tokens. Default: all tokens real.
        """
        ids = ids.to(self.device)
        # A 2D (B, S) key mask lets every position attend only to the real tokens,
        # which equals the repo 3D mask (all rows identical) and also works in
        # transformers >= 4.45, where T5 rejects 3D masks.
        mask = torch.ones_like(ids) if valid is None else valid.to(self.device).long()
        h = self.encoder(input_ids=ids, attention_mask=mask, deterministic=True)
        return (h.float() - self.latent_mean) / self.latent_std

    def add_noise(self, x, t, generator=None):
        """z_t = t * x + (1 - t) * noise_scale * noise, noise ~ N(0, I)."""
        noise = torch.randn(x.shape, generator=generator).to(x.device)
        return t * x + (1 - t) * self.noise_scale * noise

    def _t(self, value, batch):
        return torch.full((batch,), float(value), device=self.device)

    @torch.no_grad()
    def denoise(self, z, t, sc_scale=3.0):
        """One denoiser call: returns the predicted clean x_hat (B, S, 512).

        Self-conditioning input is zeros (no previous estimate), as in the first
        sampling step; sc_scale is the self-cond CFG token value (sampling uses 3).
        """
        B, S, _ = z.shape
        z_in = torch.cat([z, torch.zeros_like(z)], dim=-1)
        x_hat, _ = self.model(S)(z_in, self._t(t, B), deterministic=True,
                                 self_cond_cfg_scale=self._t(sc_scale, B))
        return x_hat

    @torch.no_grad()
    def decode_logits(self, x, sc_scale=3.0):
        """Decode mode at t = 1: vectors (B, S, 512) -> token logits (B, S, vocab)."""
        B, S, _ = x.shape
        x_in = torch.cat([x, torch.zeros_like(x)], dim=-1)
        _, logits = self.model(S)(x_in, self._t(1.0, B), deterministic=True,
                                  self_cond_cfg_scale=self._t(sc_scale, B),
                                  decoder_step_active=True)
        return logits

    def decode(self, x, sc_scale=3.0):
        return self.decode_logits(x, sc_scale).argmax(dim=-1)

    def sentence_ids(self, sentence):
        """Token ids including the trailing </s>. Our template sentences give 5 + 1."""
        return self.tokenizer(sentence)["input_ids"]
