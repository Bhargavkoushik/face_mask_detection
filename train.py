"""Local training pipeline for MaskGuard AI (Fused SVM, CBIR index, and MobileNetV2)."""

import argparse
import glob
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from maskguard_core import (
    CBIR_INDEX_PATH,
    DATA_DIR,
    LABEL_MAP,
    LABEL_NAMES,
    MOBILENET_WEIGHTS_PATH,
    MODELS_DIR,
    SVM_PIPELINE_PATH,
    build_mobilenet_v2,
    extract_cbir_descriptor,
    extract_fused_feature_single,
)


def ensure_dataset(data_dir: Path) -> tuple[Path, Path]:
    """Ensure the Face Mask Detection dataset exists locally, downloading via Kaggle if needed."""
    images_dir = data_dir / "images"
    annots_dir = data_dir / "annotations"
    if images_dir.is_dir() and annots_dir.is_dir() and any(annots_dir.glob("*.xml")):
        return images_dir, annots_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Dataset not found at {data_dir}. Attempting download via Kaggle API...")
    cmd = [
        sys.executable,
        "-m",
        "kaggle.cli",
        "datasets",
        "download",
        "-d",
        "andrewmvd/face-mask-detection",
        "--unzip",
        "-p",
        str(data_dir),
    ]
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0 or not images_dir.is_dir() or not annots_dir.is_dir():
        raise RuntimeError(
            "Could not download dataset via Kaggle CLI. "
            "Place your kaggle.json in %USERPROFILE%\\.kaggle\\kaggle.json (or ~/.kaggle/kaggle.json) "
            f"or extract the 'andrewmvd/face-mask-detection' dataset into {data_dir}."
        )
    return images_dir, annots_dir


def parse_annotation(xml_path: str) -> tuple[str, list[dict]]:
    """Parse a PASCAL VOC XML annotation file into filename and bounding-box objects."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    filename = root.find("filename").text
    objects = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        bb = obj.find("bndbox")
        xmin = int(float(bb.find("xmin").text))
        ymin = int(float(bb.find("ymin").text))
        xmax = int(float(bb.find("xmax").text))
        ymax = int(float(bb.find("ymax").text))
        objects.append({"label": name, "bbox": (xmin, ymin, xmax, ymax)})
    return filename, objects


def extract_face_patches(images_dir: Path, annots_dir: Path, target_size: tuple[int, int] = (64, 64)):
    """Load XML annotations and crop face patches from images."""
    all_annotations = {}
    for xml_path in glob.glob(str(annots_dir / "*.xml")):
        filename, objects = parse_annotation(xml_path)
        all_annotations[filename] = objects

    print(f"Annotations loaded: {len(all_annotations)} images")
    patches, labels = [], []
    for filename, objects in tqdm(all_annotations.items(), desc="Extracting patches"):
        img_path = images_dir / filename
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        for obj in objects:
            label = obj["label"]
            if label not in LABEL_MAP:
                continue
            xmin, ymin, xmax, ymax = obj["bbox"]
            xmin, ymin = max(0, xmin), max(0, ymin)
            xmax = min(img.shape[1], xmax)
            ymax = min(img.shape[0], ymax)
            if xmax <= xmin or ymax <= ymin:
                continue
            patch = img[ymin:ymax, xmin:xmax]
            if patch.size == 0:
                continue
            patches.append(cv2.resize(patch, target_size))
            labels.append(LABEL_MAP[label])
    return patches, labels


class MaskDataset(Dataset):
    """PyTorch Dataset wrapping cropped BGR face patches."""

    def __init__(self, patches, labels, transform=None):
        self.patches = patches
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        img = Image.fromarray(cv2.cvtColor(self.patches[idx], cv2.COLOR_BGR2RGB))
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(self.labels[idx], dtype=torch.long)


def train_svm_and_cbir(all_patches: list[np.ndarray], all_labels: list[int]) -> None:
    """Train HOG+Gabor+HSV -> StandardScaler -> PCA -> SVM pipeline and build CBIR index."""
    fused_features = np.array(
        [extract_fused_feature_single(p) for p in tqdm(all_patches, desc="Extracting HOG+Gabor+Color")]
    )
    X_train, X_val, y_train, y_val = train_test_split(
        fused_features, all_labels, test_size=0.2, random_state=42, stratify=all_labels
    )
    n_components = min(100, X_train.shape[0], X_train.shape[1])
    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_components, random_state=42)),
        ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True, class_weight="balanced", random_state=42)),
    ])
    print("Training StandardScaler -> PCA -> SVM pipeline...")
    svm_pipeline.fit(X_train, y_train)
    preds = svm_pipeline.predict(X_val)
    acc = (preds == np.array(y_val)).mean() * 100
    print(f"Fused SVM Validation Accuracy: {acc:.2f}%")
    print(classification_report(y_val, preds, target_names=LABEL_NAMES))
    joblib.dump(svm_pipeline, SVM_PIPELINE_PATH)
    print(f"Saved SVM pipeline to {SVM_PIPELINE_PATH}")

    cbir_descriptors = np.array(
        [extract_cbir_descriptor(p) for p in tqdm(all_patches, desc="Indexing CBIR features")]
    )
    np.savez_compressed(
        CBIR_INDEX_PATH,
        descriptors=cbir_descriptors,
        patches=np.array(all_patches, dtype=np.uint8),
        labels=np.array(all_labels, dtype=np.int64),
    )
    print(f"Saved CBIR index ({len(cbir_descriptors)} patches) to {CBIR_INDEX_PATH}")


def train_mobilenet(all_patches: list[np.ndarray], all_labels: list[int], epochs: int, batch_size: int) -> None:
    """Fine-tune MobileNetV2 on 128x128 face patches and save best checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training MobileNetV2 on device: {device}")

    cnn_patches = [cv2.resize(p, (128, 128)) for p in all_patches]
    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    X_tr, X_va, y_tr, y_va = train_test_split(
        cnn_patches, all_labels, test_size=0.2, random_state=42, stratify=all_labels
    )
    num_workers = 0 if os.name == "nt" else 2
    train_loader = DataLoader(MaskDataset(X_tr, y_tr, train_transform), batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(MaskDataset(X_va, y_va, val_transform), batch_size=batch_size, shuffle=False, num_workers=num_workers)

    mobilenet = build_mobilenet_v2(device, pretrained=True)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.5, 2.0]).to(device))
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, mobilenet.parameters()), lr=5e-4, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_acc = 0.0
    for epoch in range(epochs):
        mobilenet.train()
        running_loss = 0.0
        for imgs, lbls in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False):
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            loss = criterion(mobilenet(imgs), lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        mobilenet.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                outputs = mobilenet(imgs)
                val_loss += criterion(outputs, lbls).item()
                _, predicted = torch.max(outputs, 1)
                total += lbls.size(0)
                correct += (predicted == lbls).sum().item()

        accuracy = correct / total * 100
        scheduler.step()
        if accuracy >= best_val_acc:
            best_val_acc = accuracy
            torch.save(mobilenet.state_dict(), MOBILENET_WEIGHTS_PATH)

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | Train Loss: {running_loss / len(train_loader):.4f} "
            f"| Val Loss: {val_loss / len(val_loader):.4f} | Val Acc: {accuracy:.2f}% | Best: {best_val_acc:.2f}%"
        )
    print(f"Saved MobileNetV2 weights to {MOBILENET_WEIGHTS_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Train MaskGuard AI models locally.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    images_dir, annots_dir = ensure_dataset(args.data_dir)
    all_patches, all_labels = extract_face_patches(images_dir, annots_dir)
    print(f"Total face patches: {len(all_patches)}")

    train_svm_and_cbir(all_patches, all_labels)
    train_mobilenet(all_patches, all_labels, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
