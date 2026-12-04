import torch
import torch.nn.functional as F


def nt_xent_loss(z1, z2, temperature=0.1):
    """SimCLR NT-Xent loss for two batches of L2-normalized projections [B, D]."""
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.T) / temperature
    sim.fill_diagonal_(-float('inf'))
    labels = torch.arange(B, device=z.device)
    labels = torch.cat([labels + B, labels])
    return F.cross_entropy(sim, labels)
