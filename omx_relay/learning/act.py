"""ACT (Action Chunking with Transformers, Zhao et al. 2023) for the dual OMX.

Follows the original architecture:
  * CVAE encoder (training only): transformer over [CLS, qpos, a_t..a_t+k] -> latent z (32-D)
  * policy: ResNet18 (frozen BN, ImageNet weights) feature map -> tokens with 2-D sine position
    embedding, plus a qpos token and a latent token, through a transformer encoder; k learned
    queries through a transformer decoder -> k future actions
  * loss = L1(actions) + beta * KL;  at test time z = 0 and predictions are temporally ensembled
Without a camera (state mode), the privileged object state replaces the image tokens; that mode
exists to debug the pipeline quickly, the experiments use images.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops.misc import FrozenBatchNorm2d


def sine_pos_2d(h: int, w: int, dim: int, device) -> torch.Tensor:
    """(h*w, dim) DETR-style sine embedding."""
    half = dim // 2
    y = torch.arange(h, device=device, dtype=torch.float32).unsqueeze(1).expand(h, w) + 1
    x = torch.arange(w, device=device, dtype=torch.float32).unsqueeze(0).expand(h, w) + 1
    y = y / h * 2 * math.pi
    x = x / w * 2 * math.pi
    t = 10000 ** (2 * (torch.arange(half // 2 * 2, device=device) // 2) / half)
    py, px = y.reshape(-1, 1) / t, x.reshape(-1, 1) / t
    py = torch.stack([py[:, 0::2].sin(), py[:, 1::2].cos()], 2).flatten(1)
    px = torch.stack([px[:, 0::2].sin(), px[:, 1::2].cos()], 2).flatten(1)
    return torch.cat([py, px], 1)


class ACT(nn.Module):
    def __init__(self, qpos_dim=14, action_dim=14, state_dim=0, use_image=True, chunk=100, d_model=512,
                 n_heads=8, enc_layers=4, dec_layers=6, ff=2048, latent=32, dropout=0.1, pretrained=True,
                 stage_dim=0, hist_dim=0, n_frames=1):
        """stage_dim > 0: one extra token from a one-hot task stage. hist_dim > 0: one extra token
        from a flattened history of past joint readings. n_frames > 1: images (B, F, 3, H, W) of the
        current and past frames, each through the same backbone, tagged by a frame embedding."""
        super().__init__()
        self.chunk, self.latent, self.use_image, self.state_dim = chunk, latent, use_image, state_dim
        self.stage_dim, self.hist_dim, self.n_frames = stage_dim, hist_dim, n_frames
        self.action_dim = action_dim
        if use_image:
            rn = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None,
                                             norm_layer=FrozenBatchNorm2d)
            self.backbone = nn.Sequential(*list(rn.children())[:-2])          # (B, 512, H/32, W/32)
            self.img_proj = nn.Conv2d(512, d_model, 1)
            self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        if state_dim:
            self.state_proj = nn.Linear(state_dim, d_model)
        if stage_dim:
            self.stage_proj = nn.Linear(stage_dim, d_model)
        if hist_dim:
            self.hist_proj = nn.Sequential(nn.Linear(hist_dim, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        if n_frames > 1:
            self.frame_embed = nn.Embedding(n_frames, d_model)
        self.qpos_proj = nn.Linear(qpos_dim, d_model)
        self.latent_proj = nn.Linear(latent, d_model)
        n_extra = 2 + (1 if state_dim else 0) + (1 if stage_dim else 0) + (1 if hist_dim else 0)
        self.extra_pos = nn.Embedding(n_extra, d_model)
        self.transformer = nn.Transformer(d_model, n_heads, enc_layers, dec_layers, ff, dropout,
                                          batch_first=True, norm_first=False)
        self.queries = nn.Embedding(chunk, d_model)
        self.head = nn.Linear(d_model, action_dim)
        # CVAE encoder
        enc_layer = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout, batch_first=True)
        self.vae_enc = nn.TransformerEncoder(enc_layer, 4)
        self.vae_cls = nn.Embedding(1, d_model)
        self.vae_qpos = nn.Linear(qpos_dim, d_model)
        self.vae_act = nn.Linear(action_dim, d_model)
        self.vae_pos = nn.Embedding(chunk + 2, d_model)
        self.vae_out = nn.Linear(d_model, 2 * latent)

    def encode_latent(self, qpos, actions, is_pad):
        B = qpos.shape[0]
        tok = torch.cat([self.vae_cls.weight.expand(B, 1, -1), self.vae_qpos(qpos).unsqueeze(1),
                         self.vae_act(actions)], 1) + self.vae_pos.weight.unsqueeze(0)
        pad = torch.cat([torch.zeros((B, 2), dtype=torch.bool, device=qpos.device), is_pad], 1)
        h = self.vae_enc(tok, src_key_padding_mask=pad)[:, 0]
        mu, logvar = self.vae_out(h).chunk(2, -1)
        return mu, logvar

    def forward(self, qpos, image=None, state=None, actions=None, is_pad=None, stage=None, hist=None):
        """qpos (B, q) normalized; image (B, 3, H, W) float in [0, 1]; actions (B, k, a) normalized.
        Returns predicted actions (B, k, a) and (mu, logvar) or None."""
        B = qpos.shape[0]
        if actions is not None:
            mu, logvar = self.encode_latent(qpos, actions, is_pad)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        else:
            mu = logvar = None
            z = torch.zeros((B, self.latent), device=qpos.device)
        extra = [self.latent_proj(z), self.qpos_proj(qpos)]
        if self.state_dim:
            extra.append(self.state_proj(state))
        if self.stage_dim:
            extra.append(self.stage_proj(stage))
        if self.hist_dim:
            extra.append(self.hist_proj(hist))
        src = torch.stack(extra, 1) + self.extra_pos.weight.unsqueeze(0)
        if self.use_image:
            nf = self.n_frames
            x = image.flatten(0, 1) if nf > 1 else image                   # (B*F, 3, H, W)
            f = self.img_proj(self.backbone((x - self.img_mean) / self.img_std))
            h, w = f.shape[-2:]
            f = f.flatten(2).transpose(1, 2) + sine_pos_2d(h, w, f.shape[1], f.device).unsqueeze(0)
            if nf > 1:
                f = f.view(B, nf, h * w, -1) + self.frame_embed.weight.view(1, nf, 1, -1)
                f = f.flatten(1, 2)
            src = torch.cat([src, f], 1)
        tgt = self.queries.weight.unsqueeze(0).expand(B, -1, -1)
        out = self.transformer(src, tgt)
        return self.head(out), (mu, logvar) if mu is not None else None


def act_loss(pred, target, is_pad, stats, kl_weight=10.0):
    l1 = (F.l1_loss(pred, target, reduction="none").mean(-1) * (~is_pad)).sum() / (~is_pad).sum().clamp(min=1)
    if stats is None:
        return l1, {"l1": float(l1)}
    mu, logvar = stats
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
    return l1 + kl_weight * kl, {"l1": float(l1), "kl": float(kl)}


class TemporalEnsembler:
    """Per-env buffer of overlapping chunk predictions; returns exp-weighted mean for the current
    step (older predictions weighted more, w_i = exp(-m * i), as in the ACT paper)."""

    def __init__(self, n_envs, chunk, action_dim, device, m=0.01):
        self.n, self.k, self.a, self.m = n_envs, chunk, action_dim, m
        self.buf = torch.zeros((n_envs, chunk, chunk, action_dim), device=device)   # [env, age, offset]
        self.valid = torch.zeros((n_envs, chunk), dtype=torch.bool, device=device)

    def reset(self, ids):
        self.valid[ids] = False

    def __call__(self, chunks: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """chunks (len(ids), k, a): new predictions for envs `ids`. Returns (len(ids), a)."""
        # age every stored chunk by one step: shift offsets left
        self.buf[ids, 1:] = self.buf[ids, :-1].roll(-1, dims=2)
        self.valid[ids, 1:] = self.valid[ids, :-1].clone()
        self.buf[ids, 0] = chunks
        self.valid[ids, 0] = True
        cur = self.buf[ids, :, 0]                                   # (n, age, a): prediction for now
        age = torch.arange(self.k, device=chunks.device, dtype=torch.float32)
        w = torch.exp(-self.m * (self.k - 1 - age)).unsqueeze(0) * self.valid[ids].float()
        # stored chunk of age j predicts now at offset j; the roll above brought offset j to 0
        return (cur * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True)
