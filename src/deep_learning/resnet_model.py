from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from tqdm import tqdm

from config import BATCH_SIZE, DEVICE, FINETUNED_RESNET_PATH, NUM_WORKERS
from src.feature_extraction.cnn_features import get_cnn_transform


class LabeledCrackDataset(Dataset):
    """Disk-backed dataset for optional CPU ResNet18 fine-tuning."""

    def __init__(self, image_paths: List[str], labels: List[int], augment: bool = False):
        self.image_paths = image_paths
        self.labels = labels
        base_tf = get_cnn_transform()
        if augment:
            from torchvision import transforms

            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
        else:
            self.transform = base_tf

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img), int(self.labels[idx])


def build_resnet18_classifier(num_classes: int = 2, freeze_backbone: bool = True) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def unfreeze_last_block(model: nn.Module) -> None:
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True


def train_resnet_finetune(
    train_paths: List[str],
    train_labels: List[int],
    val_paths: List[str],
    val_labels: List[int],
    epochs: int = 4,
    warmup_epochs: int = 1,
    batch_size: int = BATCH_SIZE,
    lr: float = 1e-4,
    save_path: Path = FINETUNED_RESNET_PATH,
) -> Dict[str, List[float]]:
    device = torch.device(DEVICE)
    train_ds = LabeledCrackDataset(train_paths, train_labels, augment=True)
    val_ds = LabeledCrackDataset(val_paths, val_labels, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

    model = build_resnet18_classifier(num_classes=2, freeze_backbone=True).to(device)

    counts = np.bincount(np.array(train_labels, dtype=np.int64), minlength=2)
    weights = len(train_labels) / (2.0 * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr * 5)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        if epoch == warmup_epochs + 1:
            print("[CNN] Unfreezing layer4 for fine-tuning...")
            unfreeze_last_block(model)
            optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

        model.train()
        running_loss = 0.0
        for imgs, targets in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]", unit="batch"):
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * imgs.size(0)

        train_loss = running_loss / max(len(train_ds), 1)

        model.eval()
        val_loss_sum = 0.0
        correct = 0
        with torch.no_grad():
            for imgs, targets in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [Val]", unit="batch"):
                imgs, targets = imgs.to(device), targets.to(device)
                logits = model(imgs)
                loss = criterion(logits, targets)
                val_loss_sum += float(loss.item()) * imgs.size(0)
                preds = logits.argmax(dim=1)
                correct += int((preds == targets).sum().item())

        val_loss = val_loss_sum / max(len(val_ds), 1)
        val_acc = correct / max(len(val_ds), 1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch}/{epochs} -> train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), str(save_path))
            print(f"[CNN] Saved best checkpoint to {save_path} (val_acc={val_acc:.4f})")

    return history
