
import torch
import torch.nn.functional as F

def nt_xent(z1, z2, temperature=0.5):
    """SimCLR NT-Xent loss for two batches of paired projections."""
    z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    n = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    logits = torch.matmul(z, z.T) / temperature
    logits.fill_diagonal_(-torch.inf)
    targets = torch.cat([torch.arange(n, 2*n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(logits, targets)

def info_nce(query, positive_key, queue, temperature=0.2):
    q = F.normalize(query, dim=1)
    k = F.normalize(positive_key, dim=1)
    queue = F.normalize(queue.detach(), dim=0)
    pos = torch.sum(q * k, dim=1, keepdim=True)
    neg = torch.matmul(q, queue)
    logits = torch.cat([pos, neg], dim=1) / temperature
    labels = torch.zeros(q.size(0), dtype=torch.long, device=q.device)
    return F.cross_entropy(logits, labels)

def byol_loss(prediction, target):
    prediction = F.normalize(prediction, dim=1)
    target = F.normalize(target.detach(), dim=1)
    return 2 - 2 * (prediction * target).sum(dim=1).mean()
