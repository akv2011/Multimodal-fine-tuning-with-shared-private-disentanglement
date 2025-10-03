import os
import sys
import textwrap

from config import ROOT_DIR


def write_file(path, content):
    with open(path, "w") as f:
        f.write(textwrap.dedent(content))


def setup_toolkit():
    os.makedirs(ROOT_DIR, exist_ok=True)
    sys.path.append(ROOT_DIR)

    required_files = {
        "metrics_hooks.py",
        "fusion_mbt.py",
        "freeze_utils.py",
        "model_skeleton.py"
    }

    if not required_files.issubset(set(os.listdir(ROOT_DIR))):
        create_metrics_hooks()
        create_fusion_mbt()
        create_freeze_utils()
        create_model_skeleton()

    print(f"Toolkit ready at {ROOT_DIR}")
    print(f"Files: {os.listdir(ROOT_DIR)}")


def create_metrics_hooks():
    content = r'''
import json, time, torch
from typing import Dict
def _center(x): return x - x.mean(dim=0, keepdim=True)
@torch.no_grad()
def corr_offdiag_stats(E: torch.Tensor) -> Dict[str, float]:
    E = _center(E); E = E / (E.std(dim=0, keepdim=True) + 1e-6)
    C = (E.T @ E) / (E.size(0) - 1)
    off = C - torch.eye(C.size(0), device=C.device)
    offdiag = off[~torch.eye(C.size(0), dtype=bool, device=C.device)]
    return {"offdiag_abs_mean": offdiag.abs().mean().item(), "offdiag_abs_max": offdiag.abs().max().item()}
@torch.no_grad()
def spectral_stats(E: torch.Tensor, ks=(32,64,128)) -> Dict[str,float]:
    E = _center(E); C = (E.T @ E) / (E.size(0) - 1)
    evals = torch.linalg.eigvalsh(C).clamp_min(0); s = evals.sum()
    pr = (s**2 / (evals.pow(2).sum() + 1e-8)).item()
    ev_sorted = torch.sort(evals, descending=True).values
    ev_cum = torch.cumsum(ev_sorted, dim=0) / (ev_sorted.sum() + 1e-8)
    out = {"participation_ratio": pr, "cond_num": (ev_sorted[0] / (ev_sorted[-1] + 1e-8)).item()}
    for k in ks:
        idx = min(k-1, ev_cum.numel()-1); out[f"expl_var@{k}"] = ev_cum[idx].item()
    return out
@torch.no_grad()
def vicreg_collapse(E: torch.Tensor, target_std=1.0) -> Dict[str,float]:
    s = E.std(dim=0); return {"num_collapsed_dims": int((s < target_std).sum().item()), "mean_std": s.mean().item()}
@torch.no_grad()
def topk_dim_dup(E: torch.Tensor, k=3) -> Dict[str,float]:
    E = _center(E); E = E / (E.std(dim=0, keepdim=True) + 1e-6)
    C = (E.T @ E) / (E.size(0) - 1); D = C.size(0); C = C.clone(); C.fill_diagonal_(0.0)
    vals, _ = torch.topk(C.abs(), k=min(k, D-1), dim=1); return {"avg_topk_dim_corr": vals.mean().item()}
class RedundancyProbe:
    def all_stats(self, E: torch.Tensor):
        out = {}; out.update(corr_offdiag_stats(E)); out.update(spectral_stats(E))
        out.update(vicreg_collapse(E)); out.update(topk_dim_dup(E)); return out
@torch.no_grad()
def shared_private_alignment(zs: torch.Tensor, zp: torch.Tensor):
    assert zs.size(1) == zp.size(1), "Dims must match for cosine; pad/truncate first."
    zs_n = zs / (zs.norm(dim=1, keepdim=True) + 1e-6)
    zp_n = zp / (zp.norm(dim=1, keepdim=True) + 1e-6)
    cos = (zs_n * zp_n).sum(dim=1)
    return {"mean_sp_cos": cos.mean().item(), "p95_sp_cos": cos.quantile(0.95).item()}
@torch.no_grad()
def cross_cov_fro(zs: torch.Tensor, zp: torch.Tensor):
    D = max(zs.size(1), zp.size(1))
    def pad(x): 
        if x.size(1)==D: return x
        pad_cols = torch.zeros(x.size(0), D-x.size(1), device=x.device, dtype=x.dtype)
        return torch.cat([x, pad_cols], dim=1)
    zs = pad(zs); zp = pad(zp)
    zs_c = (zs - zs.mean(0)) / (zs.std(0)+1e-6)
    zp_c = (zp - zp.mean(0)) / (zp.std(0)+1e-6)
    C = (zs_c.T @ zp_c) / (zs.size(0)-1)
    return {"cross_cov_fro": torch.linalg.matrix_norm(C, ord='fro').item()}
class OrthoProbe:
    def sp_stats(self, zs, zp):
        out = {}; 
        try:
            if zs.size(1)==zp.size(1): out.update(shared_private_alignment(zs, zp))
        except Exception: pass
        out.update(cross_cov_fro(zs, zp)); return out
def orthogonality_loss(zs, zp, lambda_ortho: float = 0.1):
    D = max(zs.size(1), zp.size(1))
    def pad(x):
        if x.size(1)==D: return x
        pad_cols = torch.zeros(x.size(0), D-x.size(1), device=x.device, dtype=x.dtype)
        return torch.cat([x, pad_cols], dim=1)
    zs = pad(zs); zp = pad(zp)
    zs_c = (zs - zs.mean(0)) / (zs.std(0)+1e-6)
    zp_c = (zp - zp.mean(0)) / (zp.std(0)+1e-6)
    C = (zs_c.T @ zp_c) / (zs.size(0)-1)
    return lambda_ortho * torch.sum(C**2)
def log_vram_and_step_time(start_time_s: float):
    iter_time_ms = (time.time() - start_time_s) * 1000.0
    try: vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
    except Exception: vram_mb = 0.0
    return vram_mb, iter_time_ms
'''
    write_file(os.path.join(ROOT_DIR, "metrics_hooks.py"), content)


def create_fusion_mbt():
    content = r'''
import torch, torch.nn as nn
class CrossAttentionBlock(nn.Module):
    def __init__(self, dim=256, heads=4, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim); self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True, dropout=dropout)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, int(dim*mlp_ratio)), nn.GELU(), nn.Linear(int(dim*mlp_ratio), dim))
    def forward(self, latents, tokens):
        q = self.norm_q(latents); kv = self.norm_kv(tokens)
        out,_ = self.attn(q, kv, kv, need_weights=False)
        latents = latents + out; latents = latents + self.mlp(latents); return latents
class MBTFusion(nn.Module):
    def __init__(self, dim=256, num_latents=4, num_layers=2, heads=4, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_latents, dim) * 0.02)
        self.blocks = nn.ModuleList([CrossAttentionBlock(dim=dim, heads=heads, mlp_ratio=mlp_ratio, dropout=dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(dim)
    def forward(self, tokens_concat: torch.Tensor) -> torch.Tensor:
        B = tokens_concat.size(0); lat = self.latents.expand(B, -1, -1)
        for blk in self.blocks: lat = blk(lat, tokens_concat)
        return self.norm(lat).mean(dim=1)
'''
    write_file(os.path.join(ROOT_DIR, "fusion_mbt.py"), content)


def create_freeze_utils():
    content = r'''
import torch.nn as nn
def freeze_all(module: nn.Module):
    for p in module.parameters(): p.requires_grad = False
def count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
def unfreeze_last_k_transformer_blocks(hf_transformer: nn.Module, k: int = 1):
    layers = None
    for attr in ["encoder","transformer","vision_model","text_model"]:
        if hasattr(hf_transformer, attr):
            sub = getattr(hf_transformer, attr)
            if hasattr(sub,"layer"): layers = sub.layer; break
            if hasattr(sub,"layers"): layers = sub.layers; break
    if not layers or k<=0: return
    for blk in layers[-k:]:
        for p in blk.parameters(): p.requires_grad = True
def enable_bitfit(module: nn.Module, layernorm_only: bool = True):
    for name, p in module.named_parameters():
        p.requires_grad = False
        if "bias" in name: p.requires_grad = True
        if layernorm_only and any(s in name.lower() for s in ["layernorm","ln"]): p.requires_grad = True
'''
    write_file(os.path.join(ROOT_DIR, "freeze_utils.py"), content)


def create_model_skeleton():
    content = r'''
import torch
import torch.nn as nn
from fusion_mbt import MBTFusion
from metrics_hooks import orthogonality_loss as _ortho_loss

class ModalityHead(nn.Module):
    def __init__(self, in_dim, shared=256, private=128, hid=512):
        super().__init__()
        self.pre_ln = nn.LayerNorm(in_dim, elementwise_affine=True)
        self.shared_mlp = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(), nn.Linear(hid, shared))
        self.shared_ln = nn.LayerNorm(shared, elementwise_affine=True)
        self.private_mlp = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(), nn.Linear(hid, private))
    def forward(self, x):
        x = self.pre_ln(x)
        z_s = self.shared_mlp(x)
        z_s = self.shared_ln(z_s)
        z_p = self.private_mlp(x)
        return z_s, z_p

class MultiModalTiny(nn.Module):
    def __init__(self, dim=256, num_latents=4, num_layers=2, lambda_ortho=0.1, in_dims=dict(img=768, txt=768, aud=768)):
        super().__init__()
        self.lambda_ortho = lambda_ortho
        self.img_head = ModalityHead(in_dim=in_dims["img"], shared=dim, private=128)
        self.txt_head = ModalityHead(in_dim=in_dims["txt"], shared=dim, private=128)
        self.aud_head = ModalityHead(in_dim=in_dims["aud"], shared=dim, private=128)
        self.fusion = MBTFusion(dim=dim, num_latents=num_latents, num_layers=num_layers)
        self.classifier = nn.Linear(dim, 2)
    def forward(self, img_feat, txt_feat, aud_feat, compute_losses=True):
        zsi, zpi = self.img_head(img_feat)
        zst, zpt = self.txt_head(txt_feat)
        zsa, zpa = self.aud_head(aud_feat)
        tokens = torch.stack([zsi, zst, zsa], dim=1)
        fused = self.fusion(tokens)
        logits = self.classifier(fused)
        losses = {}
        if compute_losses:
            L_ortho = _ortho_loss(zsi, zpi, self.lambda_ortho)
            L_ortho += _ortho_loss(zst, zpt, self.lambda_ortho)
            L_ortho += _ortho_loss(zsa, zpa, self.lambda_ortho)
            losses["L_ortho"] = L_ortho
        return logits, dict(zsi=zsi, zpi=zpi, zst=zst, zpt=zpt, zsa=zsa, zpa=zpa), losses
'''
    write_file(os.path.join(ROOT_DIR, "model_skeleton.py"), content)
