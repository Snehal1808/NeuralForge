
import torch
import torch.nn as nn
from tqdm.auto import tqdm
from neuralforge.models.backbones import build_backbone

class Classifier(nn.Module):
    def __init__(self, num_classes=10, backbone="resnet18", image_size=32):
        super().__init__()
        self.encoder, dim = build_backbone(backbone, image_size)
        self.head = nn.Linear(dim, num_classes)
    def forward(self, x):
        return self.head(self.encoder(x))

def train_supervised(model, train_loader, test_loader, epochs, device, lr=1e-3):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs+1):
        model.train(); total = correct = n = 0
        for x,y in tqdm(train_loader, desc=f"supervised {epoch}/{epochs}"):
            x,y=x.to(device),y.to(device)
            opt.zero_grad(); logits=model(x); loss=criterion(logits,y)
            loss.backward(); opt.step()
            total += loss.item()*len(y); correct += (logits.argmax(1)==y).sum().item(); n += len(y)
        model.eval(); test_correct=test_n=0
        with torch.no_grad():
            for x,y in test_loader:
                x,y=x.to(device),y.to(device)
                test_correct += (model(x).argmax(1)==y).sum().item(); test_n += len(y)
        history.append({"epoch":epoch,"train_loss":total/n,"train_accuracy":correct/n,
                        "test_accuracy":test_correct/test_n})
    return history
