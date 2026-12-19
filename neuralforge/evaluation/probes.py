
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

@torch.no_grad()
def extract_features(encoder, loader, device):
    encoder.eval()
    features, labels = [], []
    for x, y in loader:
        x = x.to(device)
        h = encoder(x)
        features.append(h.cpu())
        labels.append(y.cpu())
    return torch.cat(features).numpy(), torch.cat(labels).numpy()

def train_linear_probe(train_x, train_y, test_x, test_y, epochs=50, lr=1e-2, device="cpu"):
    xtr = torch.tensor(train_x, dtype=torch.float32, device=device)
    ytr = torch.tensor(train_y, dtype=torch.long, device=device)
    xte = torch.tensor(test_x, dtype=torch.float32, device=device)
    clf = nn.Linear(xtr.shape[1], int(np.max(train_y))+1).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        clf.train(); opt.zero_grad()
        loss = F.cross_entropy(clf(xtr), ytr)
        loss.backward(); opt.step()
    clf.eval()
    with torch.no_grad():
        pred = clf(xte).argmax(1).cpu().numpy()
    return {"accuracy": accuracy_score(test_y, pred),
            "macro_f1": f1_score(test_y, pred, average="macro")}, clf

def knn_evaluate(train_x, train_y, test_x, test_y, k=20):
    clf = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance")
    clf.fit(train_x, train_y)
    pred = clf.predict(test_x)
    return {"accuracy": accuracy_score(test_y, pred),
            "macro_f1": f1_score(test_y, pred, average="macro")}

def make_label_subset(features, labels, fraction, seed=42):
    rng = np.random.default_rng(seed)
    selected = []
    for cls in np.unique(labels):
        ids = np.where(labels == cls)[0]
        rng.shuffle(ids)
        selected.extend(ids[:max(1, int(len(ids)*fraction))])
    selected = np.array(selected)
    return features[selected], labels[selected]
