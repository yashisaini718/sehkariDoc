import cv2
import numpy as np
import unicodedata
import re
from typing import Tuple, Dict, Any
from pathlib import Path

def calculate_image_quality_metrics(image: np.ndarray) -> Dict[str, Any]:
    """
    Computes DPI approximation, contrast variance, brightness,
    and skew angle to assess scanning quality.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Sharpness / Blur estimation via Laplacian variance
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    sharpness_score = min(1.0, laplacian_var / 500.0)

    # Brightness and Contrast
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    contrast_score = min(1.0, contrast / 70.0)

    # Skew detection
    skew_angle = estimate_skew_angle(gray)
    is_skewed = abs(skew_angle) > 0.75

    # Overall image quality index (0.0 to 1.0)
    quality_score = round(float((sharpness_score * 0.45) + (contrast_score * 0.45) + (0.1 if not is_skewed else 0.05)), 2)

    return {
        "sharpness_var": round(float(laplacian_var), 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "skew_angle": round(float(skew_angle), 2),
        "is_skewed": is_skewed,
        "quality_score": quality_score,
        "dimensions": {"width": image.shape[1], "height": image.shape[0]}
    }

def estimate_skew_angle(gray_image: np.ndarray) -> float:
    """
    Detects the tilt/skew angle in degrees using contour bounding box orientation.
    """
    try:
        # Binarize with Otsu
        thresh = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        
        # Find coordinates of all non-zero pixels
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 50:
            return 0.0

        angle = cv2.minAreaRect(coords)[-1]
        
        # Adjust angle logic for OpenCV minAreaRect format
        if angle < -45:
            angle = -(90 + angle)
        elif angle > 45:
            angle = 90 - angle
        else:
            angle = -angle

        # Clamp extreme values (e.g. false positives on logos or tables)
        if abs(angle) > 45.0:
            return 0.0
        return float(angle)
    except Exception:
        return 0.0

def deskew_image(image: np.ndarray, angle: float) -> np.ndarray:
    """
    Rotates image to correct skew.
    """
    if abs(angle) < 0.5:
        return image

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    deskewed = cv2.warpAffine(
        image, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )
    return deskewed

def remove_noise_and_binarize(image: np.ndarray) -> np.ndarray:
    """
    Applies Gaussian adaptive thresholding and morphological filtering
    to remove background scan noise, dark margins, and ink bleed.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Denoise using fast bilateral or median filter
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)

    # Adaptive binarization suitable for scanned Hindi documents
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 21, 11
    )

    # Morphological opening to eliminate isolated pixel salt-and-pepper noise
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    return cleaned

def preprocess_document_image(input_path: str, output_path: str) -> Dict[str, Any]:
    """
    High-level OpenCV preprocessing pipeline for single document page image.
    """
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Could not load image at {input_path}")

    metrics_before = calculate_image_quality_metrics(img)
    processed = img.copy()
    applied_operations = []

    # Deskew if needed
    if metrics_before["is_skewed"] and abs(metrics_before["skew_angle"]) > 0.75:
        processed = deskew_image(processed, metrics_before["skew_angle"])
        applied_operations.append(f"Deskewed by {metrics_before['skew_angle']} deg")

    # If low contrast or noisy, binarize & denoise
    if metrics_before["quality_score"] < 0.75 or metrics_before["contrast"] < 40:
        processed = remove_noise_and_binarize(processed)
        applied_operations.append("Bilateral Denoising + Adaptive Binarization")
    else:
        # Mild sharpening
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        processed = cv2.filter2D(processed, -1, kernel)
        applied_operations.append("Kernel Sharpening")

    cv2.imwrite(output_path, processed)
    metrics_after = calculate_image_quality_metrics(processed)

    return {
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "applied_operations": applied_operations,
        "output_path": output_path
    }

def clean_hindi_devanagari_text(text: str) -> str:
    """
    Cleans up broken Devanagari characters, matras, halants,
    and standardizes typical Hindi government document tokens.
    """
    if not text:
        return ""

    # 1. Unicode Normalization (NFC joins decomposed Devanagari characters)
    normalized = unicodedata.normalize("NFC", text)

    # 2. Fix broken Hindi punctuation and symbols
    # Standardize Hindi full stop (Purna Viram | -> ।)
    normalized = re.sub(r'(\s)\|(\s|\n)', r'\1।\2', normalized)
    normalized = re.sub(r'(\w)\s*\|\s*$', r'\1।', normalized, flags=re.MULTILINE)

    # 3. Fix common OCR mistakes in official Hindi circular keywords
    corrections = {
        r'पत्रा\s*क\s*:': 'पत्रांक:',
        r'प\s*त्\s*रा\s*ंक': 'पत्रांक',
        r'दिना\s*क\s*:': 'दिनांक:',
        r'दि\s*ना\s*ंक': 'दिनांक',
        r'वि\s*ष\s*य\s*:': 'विषय:',
        r'शासना\s*देश': 'शासनादेश',
        r'कार्या\s*लय': 'कार्यालय',
        r'आदेशा\s*नुसार': 'आदेशानुसार',
        r'अधिसू\s*चना': 'अधिसूचना',
        r'प्रति\s*लिपि': 'प्रतिलिपि',
        r'महो\s*दय': 'महोदय',
        r'महानि\s*देशक': 'महानिदेशक',
        r'अनु\s*भाग': 'अनुभाग',
        r'स\s*ख्या\s*:': 'संख्या:',
    }

    for pattern, replacement in corrections.items():
        normalized = re.sub(pattern, replacement, normalized)

    # 4. Remove excessive non-character garbage OCR artifacts (e.g. "©§~±")
    normalized = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', normalized)
    
    # 5. Fix repetitive whitespace and line breaks
    normalized = re.sub(r'[ \t]+', ' ', normalized)
    normalized = re.sub(r'\n{3,}', '\n\n', normalized)

    return normalized.strip()
