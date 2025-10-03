import torch

from config import AUGMENTATION_CONFIG


def augment_features(x, noise_std=None, drop_p=None):
    if noise_std is None:
        noise_std = AUGMENTATION_CONFIG["noise_std"]
    if drop_p is None:
        drop_p = AUGMENTATION_CONFIG["drop_p"]
    
    x = x + noise_std * torch.randn_like(x)
    if drop_p > 0:
        mask = (torch.rand_like(x) > drop_p).float()
        x = x * mask
    return x


def corr_offdiag(E):
    Ez = (E - E.mean(0, keepdim=True)) / (E.std(0, keepdim=True) + 1e-6)
    C = (Ez.T @ Ez) / (E.size(0) - 1)
    off = C - torch.diag(torch.diag(C))
    return off.pow(2).mean()


def variance_term(E, gamma=1.0, eps=1e-4):
    s = E.std(0) + eps
    return torch.mean(torch.relu(gamma - s).pow(2))


def barlow_twins_loss(z1, z2, lambd=5e-3):
    z1n = (z1 - z1.mean(0, True)) / (z1.std(0, True) + 1e-6)
    z2n = (z2 - z2.mean(0, True)) / (z2.std(0, True) + 1e-6)
    C = (z1n.T @ z2n) / (z1n.size(0) - 1)
    on = torch.diagonal(C) - 1
    off = C - torch.diag(torch.diag(C))
    return (on.pow(2).sum() + lambd * off.pow(2).sum()) / z1n.size(1)


def compute_decorrelation_loss(z1, z2, w_bt=1.0, w_cov=5.0, w_var=60.0):
    bt_loss = barlow_twins_loss(z1, z2, lambd=1e-2)
    cov_loss = corr_offdiag(z1) + corr_offdiag(z2)
    var_loss = variance_term(z1, gamma=1.0) + variance_term(z2, gamma=1.0)
    
    return w_bt * bt_loss + w_cov * cov_loss + w_var * var_loss
