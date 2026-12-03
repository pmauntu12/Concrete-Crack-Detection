from pathlib import Path
from typing import List, Optional
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

from config import BATCH_SIZE, CNN_IMAGE_SIZE, DEVICE, FINETUNED_RESNET_PATH, NUM_WORKERS


def get_cnn_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(CNN_IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


class ImagePathDataset(Dataset):
    """Lazy image loader so 56,000+ images are never loaded into RAM at once."""

    def __init__(self, image_paths: List[str], transform: transforms.Compose):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img)


class ResNet18FeatureExtractor:
    """Extracts 512-dimensional embeddings from pretrained or fine-tuned ResNet18."""

    def __init__(self, checkpoint_path: Optional[Path] = None, device: str = DEVICE):
        self.device = torch.device(device)
        self.transform = get_cnn_transform()

        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)

        ckpt = checkpoint_path or FINETUNED_RESNET_PATH
        if ckpt is not None and Path(ckpt).exists():
            state = torch.load(str(ckpt), map_location=self.device, weights_only=True)
            if "fc.weight" in state and state["fc.weight"].shape[0] != 1000:
                model.fc = nn.Linear(model.fc.in_features, state["fc.weight"].shape[0])
            model.load_state_dict(state, strict=False)
            print(f"[CNN] Loaded fine-tuned checkpoint from {ckpt}")
        else:
            print("[CNN] Using ImageNet-pretrained ResNet18 backbone (frozen).")

        model.fc = nn.Identity()
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
        self.model = model.to(self.device)

    @torch.no_grad()
    def extract_batch_paths(
        self,
        image_paths: List[str],
        batch_size: int = BATCH_SIZE,
        num_workers: int = NUM_WORKERS,
        desc: str = "ResNet18 features",
    ) -> np.ndarray:
        dataset = ImagePathDataset(image_paths, self.transform)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        )
        embeddings: List[np.ndarray] = []
        for batch in tqdm(loader, desc=desc, unit="batch"):
            batch = batch.to(self.device)
            feats = self.model(batch)
            embeddings.append(feats.cpu().numpy().astype(np.float32))
        if not embeddings:
            return np.empty((0, 512), dtype=np.float32)
        return np.vstack(embeddings)

    @torch.no_grad()
    def extract_single_rgb(self, rgb_img: np.ndarray) -> np.ndarray:
        pil_img = Image.fromarray(rgb_img).convert("RGB")
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        feat = self.model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
        return feat
