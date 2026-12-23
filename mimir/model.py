"""The MIMIR head on frozen UNI tokens.

Input: one field of view (FOV), up to 2048 fixed and 2048 moving tokens (UNI descriptors + positions normalised to [-1, 1]
by the FOV's tile bounding box). Output: a dense displacement field [2, G, G] over the FOV (moving -> fixed, normalised units).

  tokens      feature_proj(UNI) + Fourier-feature positional encoding
  matching    6 blocks: self-attention within each slide (weights shared by the two) alternating with cross-attention
              moving -> fixed (s, c, s, c, s, c); every attention gets an additive locality bias -alpha |x_i - x_j|^2
  match       last cross-attention A: per moving token d_i = sum_j A_ij y_j - x_i and confidence max_j A_ij
  decoder     12 x 12 control-point queries attend to the matched moving tokens (match displacement + confidence injected);
              control displacement = locality-weighted average of d_i + MLP residual, bounded by max_disp (tanh)
  field       cubic B-spline (partition of unity) from the 12 x 12 control grid to G x G: smooth by construction

Released checkpoints (Hugging Face, REPO_ID): mimir_stable (the paper's model), mimir_stable_crossstain (fine-tuned on
cross-stain sections) and the ablation models under ablation/. Each is a folder with config.json and model.safetensors.
"""
import json
import math
import os
from pathlib import Path

import torch
import torch.nn as nn


class CoordinateEncoder(nn.Module):
    """2-D position -> D: random Fourier features (learnable frequencies) + MLP."""

    def __init__(self, dim, num_fourier=64, sigma=10.0):
        super().__init__()
        self.B = nn.Parameter(torch.randn(num_fourier, 2) * sigma)
        self.mlp = nn.Sequential(nn.Linear(2 * num_fourier, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim))

    def forward(self, c):
        p = 2 * math.pi * c @ self.B.t()
        return self.mlp(torch.cat([torch.sin(p), torch.cos(p)], -1))


class AttnBlock(nn.Module):
    """pre-norm attention block (self-attention when kv is None) with an optional additive bias on the logits."""

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm_q, self.norm_kv, self.norm_ff = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        h = int(dim * mlp_ratio)
        self.ff = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Dropout(0.0), nn.Linear(h, dim), nn.Dropout(0.0))

    def forward(self, q, kv=None, bias=None, return_weights=False):
        kv = self.norm_kv(q if kv is None else kv)
        a, w = self.attn(self.norm_q(q), kv, kv, need_weights=return_weights, average_attn_weights=True, attn_mask=bias)
        q = q + a
        q = q + self.ff(self.norm_ff(q))
        return (q, w) if return_weights else q


def _bspline_weights(G, K):
    """[G, K] cubic B-spline weights from K control points to G output points (both spanning [-1, 1]), rows sum to 1."""
    t = (torch.linspace(0, K - 1, G)[:, None] - torch.arange(K).float()[None]).abs()
    w = torch.where(t < 1, 2.0 / 3.0 - t ** 2 + 0.5 * t ** 3, torch.where(t < 2, (2.0 - t).clamp(min=0) ** 3 / 6.0, torch.zeros_like(t)))
    return w / w.sum(1, keepdim=True).clamp(min=1e-8)


class BSplineFFD(nn.Module):
    def __init__(self, grid_size, n_control):
        super().__init__()
        self.n_control = n_control
        self.register_buffer("W", _bspline_weights(grid_size, n_control))

    def forward(self, ctrl):                                  # [B, K*K, 2] -> [B, 2, G, G]
        phi = ctrl.view(ctrl.shape[0], self.n_control, self.n_control, 2).permute(0, 3, 1, 2)
        return torch.einsum("gk,bckl,hl->bcgh", self.W, phi, self.W).contiguous()


class MIMIR(nn.Module):
    def __init__(self, feature_dim=1024, hidden_dim=1024, num_layers=6, heads=8, mlp_ratio=4.0, dist_alpha=30.0,
                 max_disp=0.15, n_control=12, bspline_grid=96):
        super().__init__()
        self.heads, self.dist_alpha, self.max_disp = heads, dist_alpha, max_disp
        n_self = num_layers // 2; n_cross = num_layers - n_self
        self.feature_proj = nn.Linear(feature_dim, hidden_dim)
        self.coord_enc = CoordinateEncoder(hidden_dim)
        self.self_blocks = nn.ModuleList([AttnBlock(hidden_dim, heads, mlp_ratio) for _ in range(n_self)])
        self.cross_attn_layers = nn.ModuleList([AttnBlock(hidden_dim, heads, mlp_ratio) for _ in range(n_cross)])
        order, si, ci = [], 0, 0
        while len(order) < num_layers:                        # s, c, s, c, ... ending on cross
            if si < n_self:
                order.append(("s", si)); si += 1
            if ci < n_cross and len(order) < num_layers:
                order.append(("c", ci)); ci += 1
        self.block_order = order
        cg = torch.linspace(-1, 1, n_control); gy, gx = torch.meshgrid(cg, cg, indexing="ij")
        self.register_buffer("control_grid", torch.stack([gx.flatten(), gy.flatten()], -1))
        self.disp_proj = nn.Linear(3, hidden_dim)
        self.decoder = AttnBlock(hidden_dim, heads, mlp_ratio)
        self.disp_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 2))
        nn.init.zeros_(self.disp_head[-1].weight); nn.init.zeros_(self.disp_head[-1].bias)   # starts at the geometric base
        self.bspline = BSplineFFD(bspline_grid, n_control)

    def _bias(self, a, b):
        return (-self.dist_alpha * torch.cdist(a, b).pow(2)).repeat_interleave(self.heads, dim=0)

    def forward(self, f_fix, f_mov, c_fix, c_mov, return_attn=False):
        """f_*: [B, N, 1024] UNI tokens, c_*: [B, N, 2] normalised positions -> field [B, 2, G, G] (+ attention list)."""
        ref = self.feature_proj(f_fix) + self.coord_enc(c_fix)
        mov = self.feature_proj(f_mov) + self.coord_enc(c_mov)
        rb, mb, cb = self._bias(c_fix, c_fix), self._bias(c_mov, c_mov), self._bias(c_mov, c_fix)
        attn = []
        for kind, i in self.block_order:
            if kind == "s":
                ref, mov = self.self_blocks[i](ref, bias=rb), self.self_blocks[i](mov, bias=mb)
            else:
                mov, w = self.cross_attn_layers[i](mov, ref, bias=cb, return_weights=True); attn.append(w)
        A = attn[-1]
        d = torch.bmm(A, c_fix) - c_mov                          # match displacement per moving token
        conf = A.max(-1, keepdim=True).values
        B = mov.shape[0]; cq = self.control_grid.unsqueeze(0).expand(B, -1, -1)
        loc = -self.dist_alpha * torch.cdist(cq, c_mov).pow(2)
        base = torch.bmm(torch.softmax(loc, dim=-1), d)
        Q = self.coord_enc(self.control_grid).unsqueeze(0).expand(B, -1, -1)
        dec = self.decoder(Q, mov + self.disp_proj(torch.cat([d, conf], -1)), bias=loc.repeat_interleave(self.heads, dim=0))
        ctrl = base + self.disp_head(dec)
        if self.max_disp > 0:
            ctrl = self.max_disp * torch.tanh(ctrl / self.max_disp)
        field = self.bspline(ctrl)
        return (field, attn) if return_attn else field


REPO_ID = os.environ.get("MIMIR_HF_REPO", "rkinakhuc3m/mimir")
DEFAULT = "mimir_stable"


def resolve(source=DEFAULT):
    """(config.json, model.safetensors) of a checkpoint: a release name (downloaded once from REPO_ID and cached by
    huggingface_hub), a local folder holding both files, or a local .safetensors file with config.json next to it."""
    p = Path(source)
    if p.is_dir():
        return p / "config.json", p / "model.safetensors"
    if p.suffix == ".safetensors" and p.exists():
        return p.with_name("config.json"), p
    if not REPO_ID:
        raise FileNotFoundError(
            f"No local checkpoint at {source!s}. Pass a folder containing config.json and model.safetensors "
            "or set MIMIR_HF_REPO to a Hugging Face repository containing the requested checkpoint."
        )
    from huggingface_hub import hf_hub_download
    return (Path(hf_hub_download(REPO_ID, f"{source}/config.json")), Path(hf_hub_download(REPO_ID, f"{source}/model.safetensors")))


def load(source=DEFAULT, device="cuda"):
    """MIMIR head from a released checkpoint (see resolve) -> eval-mode model with .config (the checkpoint's config.json)."""
    from safetensors.torch import load_file
    cfg_f, w_f = resolve(source)
    cfg = json.load(open(cfg_f))
    m = MIMIR(**cfg["model"]); m.load_state_dict(load_file(str(w_f)), strict=True)
    m.config = cfg
    return m.to(device).eval()
