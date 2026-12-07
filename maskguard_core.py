"""Shared CV, feature extraction, and model utilities for MaskGuard AI."""

from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from skimage.feature import hog
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "facemask"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

MOBILENET_WEIGHTS_PATH = MODELS_DIR / "mask_mobilenet_best.pth"
SVM_PIPELINE_PATH = MODELS_DIR / "svm_pipeline.joblib"
CBIR_INDEX_PATH = MODELS_DIR / "cbir_index.npz"

LABEL_MAP = {
    "with_mask": 0,
    "without_mask": 1,
    "mask_weared_incorrect": 2,
}
LABEL_NAMES = ["With Mask", "Without Mask", "Incorrect Mask"]
LABEL_COLORS = [(0, 220, 100), (0, 60, 255), (0, 165, 255)]

NIGHT_MODE_BRIGHTNESS_THRESHOLD = 80

_CASCADE_ALT2 = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
)
_CASCADE_DEFAULT = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

CNN_INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_gabor_bank(num_orientations: int = 4, num_frequencies: int = 4) -> list[np.ndarray]:
    """Build a bank of Gabor filter kernels across orientations and frequencies."""
    kernels = []
    for theta_idx in range(num_orientations):
        theta = theta_idx * np.pi / num_orientations
        for freq_idx in range(num_frequencies):
            frequency = 0.05 + freq_idx * 0.1
            kernel = cv2.getGaborKernel(
                ksize=(9, 9),
                sigma=3.0,
                theta=theta,
                lambd=1.0 / frequency,
                gamma=0.5,
                psi=0,
            )
            kernel = kernel / (1.5 * kernel.sum() + 1e-6)
            kernels.append(kernel)
    return kernels


GABOR_KERNELS = build_gabor_bank()


def extract_gabor_features(gray_patch: np.ndarray, kernels: list[np.ndarray] = GABOR_KERNELS) -> np.ndarray:
    """Extract Gabor energy features (mean and std per kernel)."""
    features = []
    for kernel in kernels:
        filtered = cv2.filter2D(gray_patch, cv2.CV_64F, kernel)
        features.append(filtered.mean())
        features.append(filtered.std())
    return np.array(features, dtype=np.float64)


def extract_color_histogram(bgr_patch: np.ndarray, bins: tuple[int, int, int] = (8, 8, 8)) -> np.ndarray:
    """Extract a normalized 3D HSV color histogram."""
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def extract_hog_features_single(gray_patch: np.ndarray) -> np.ndarray:
    """Extract HOG descriptor from a grayscale face patch."""
    return hog(
        gray_patch,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=False,
        feature_vector=True,
    )


def extract_fused_feature_single(bgr_patch: np.ndarray, kernels: list[np.ndarray] = GABOR_KERNELS) -> np.ndarray:
    """Extract concatenated HOG + Gabor + HSV color histogram descriptor for a 64x64 BGR patch."""
    gray = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2GRAY)
    hog_feat = extract_hog_features_single(gray)
    gabor_feat = extract_gabor_features(gray, kernels)
    color_feat = extract_color_histogram(bgr_patch)
    return np.concatenate([hog_feat, gabor_feat, color_feat])


def extract_cbir_descriptor(bgr_patch: np.ndarray, kernels: list[np.ndarray] = GABOR_KERNELS) -> np.ndarray:
    """Extract CBIR descriptor combining HSV color histogram and Gabor texture energy."""
    color_hist = extract_color_histogram(bgr_patch)
    gray = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2GRAY)
    gabor_feat = extract_gabor_features(gray, kernels)
    return np.concatenate([color_hist, gabor_feat])


def detect_faces(gray: np.ndarray, sensitivity: float = 1.0) -> list[tuple[int, int, int, int]]:
    """Detect faces using CLAHE preprocessing and primary/fallback Haar cascades."""
    gray_clahe = _CLAHE.apply(gray)
    min_neighbors = max(3, int(7 - sensitivity * 2))
    min_face_size = max(30, int(70 - sensitivity * 20))
    scale_factor = max(1.05, 1.15 - (sensitivity * 0.05))

    faces = _CASCADE_ALT2.detectMultiScale(
        gray_clahe,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(min_face_size, min_face_size),
    )
    if len(faces) == 0:
        faces = _CASCADE_DEFAULT.detectMultiScale(
            gray_clahe,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(min_face_size, min_face_size),
        )
    return [(int(x), int(y), int(x + w), int(y + h)) for (x, y, w, h) in faces]


def apply_gamma_correction(frame_bgr: np.ndarray, auto: bool = True) -> tuple[np.ndarray, bool, float, float]:
    """Apply adaptive gamma LUT to brighten dark frames."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(gray.mean())

    if auto and mean_brightness >= NIGHT_MODE_BRIGHTNESS_THRESHOLD:
        return frame_bgr, False, mean_brightness, 1.0

    ratio = mean_brightness / NIGHT_MODE_BRIGHTNESS_THRESHOLD
    gamma = float(np.clip(2.5 - ratio * 1.3, 1.1, 2.5))
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
    corrected = cv2.LUT(frame_bgr, table)
    return corrected, True, mean_brightness, gamma


def apply_morphological_ops(face_patch: np.ndarray) -> tuple[np.ndarray, list, np.ndarray]:
    """Segment light-colored mask region in HSV space using morphological close/open/dilate."""
    hsv = cv2.cvtColor(face_patch, cv2.COLOR_BGR2HSV)
    mask_region = cv2.inRange(hsv, np.array([0, 0, 150]), np.array([180, 80, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_region = cv2.morphologyEx(mask_region, cv2.MORPH_CLOSE, kernel)
    mask_region = cv2.morphologyEx(mask_region, cv2.MORPH_OPEN, kernel)
    mask_region = cv2.dilate(mask_region, kernel, iterations=2)
    contours, _ = cv2.findContours(mask_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    vis = face_patch.copy()
    cv2.drawContours(vis, contours, -1, (0, 255, 200), 2)
    return mask_region, contours, vis


def build_mobilenet_v2(device: torch.device, pretrained: bool = True) -> nn.Module:
    """Create MobileNetV2 classifier with frozen early layers and a 3-class head."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    for param in model.features[:14].parameters():
        param.requires_grad = False
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.last_channel, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, len(LABEL_NAMES)),
    )
    return model.to(device)
