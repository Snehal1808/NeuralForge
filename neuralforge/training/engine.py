
import math, os, csv
import torch
from torch.amp import GradScaler, autocast
from tqdm.auto import tqdm
from neuralforge.losses.contrastive import nt_xent, byol_loss, info_nce
from neuralforge.utils import ensure_dir, save_checkpoint

def _views(batch, device):
    views, _labels = batch
    x1, x2 = views
    return x1.to(device, non_blocking=True), x2.to(device, non_blocking=True)

def train_ssl(model, loader, method, epochs, optimizer, device, temperature=0.5,
              amp=True, checkpoint_dir="outputs/checkpoints", log_path="outputs/results/training_metrics.csv"):
    ensure_dir(checkpoint_dir); ensure_dir(os.path.dirname(log_path))
    scaler = GradScaler("cuda", enabled=(amp and device.type == "cuda"))
    rows = []
    for epoch in range(1, epochs+1):
        model.train()
        total, count = 0.0, 0
        pbar = tqdm(loader, desc=f"{method} epoch {epoch}/{epochs}")
        for batch in pbar:
            x1, x2 = _views(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=(amp and device.type == "cuda")):
                if method == "simclr":
                    _, z1 = model(x1); _, z2 = model(x2)
                    loss = nt_xent(z1, z2, temperature)
                elif method == "byol":
                    _, p1 = model.forward_online(x1)
                    _, p2 = model.forward_online(x2)
                    with torch.no_grad():
                        t1 = model.forward_target(x1)
                        t2 = model.forward_target(x2)
                    loss = 0.5 * (byol_loss(p1, t2) + byol_loss(p2, t1))
                elif method == "moco":
                    model.update_key_encoder()
                    q = model.encode_query(x1)
                    with torch.no_grad():
                        k = model.encode_key(x2)
                    loss = info_nce(q, k, model.queue.clone().detach(), temperature)
                else:
                    raise ValueError(method)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            if method == "byol":
                model.update_target()
            elif method == "moco":
                model.enqueue(k)
            total += loss.item() * x1.size(0); count += x1.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        avg = total / max(count, 1)
        rows.append({"epoch": epoch, "method": method, "loss": avg})
        save_checkpoint(os.path.join(checkpoint_dir, f"{method}_latest.pt"), model, optimizer, epoch)
        if epoch == 1 or avg < min(r["loss"] for r in rows[:-1]):
            save_checkpoint(os.path.join(checkpoint_dir, f"{method}_best.pt"), model, optimizer, epoch, avg)
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch","method","loss"]); writer.writeheader(); writer.writerows(rows)
    return rows
