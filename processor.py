import cv2
import os
import json
import numpy as np
from PIL import Image, ImageOps
from config import *

# -------------------------
# Load face detector
# -------------------------

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -------------------------
# Image loading (FIXES EXIF)
# -------------------------

def load_image_correct_orientation(path):
    pil_img = Image.open(path)
    pil_img = ImageOps.exif_transpose(pil_img)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# -------------------------
# Utility functions
# -------------------------

def normalize_image(img, target_width=TARGET_FORM_WIDTH):
    h, w = img.shape[:2]
    scale = target_width / w
    new_h = int(h * scale)
    return cv2.resize(img, (target_width, new_h))

def crop_fixed_roi(img):
    h, w = img.shape[:2]
    x1 = int(w * ROI["x_min"])
    x2 = int(w * ROI["x_max"])
    y1 = int(h * ROI["y_min"])
    y2 = int(h * ROI["y_max"])
    return img[y1:y2, x1:x2]

# -------------------------
# Perspective severity (LOG ONLY)
# -------------------------

def perspective_severity_score(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return 1.0

    c = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    (w, h) = rect[1]

    if w == 0 or h == 0:
        return 1.0

    aspect = max(w, h) / min(w, h)
    ideal = 1.41
    return abs(aspect - ideal) / ideal

# -------------------------
# Face refinement with rotation fallback
# -------------------------

def crop_with_padding(img, faces):
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

    pad_x = int(0.45 * w)
    pad_y = int(0.55 * h)

    x1 = max(x - pad_x, 0)
    y1 = max(y - pad_y, 0)
    x2 = min(x + w + pad_x, img.shape[1])
    y2 = min(y + h + pad_y, img.shape[0])

    return img[y1:y2, x1:x2]

def refine_with_face_detection(img):
    rotations = [
        (img, "0deg"),
        (cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), "90cw"),
        (cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), "90ccw")
    ]

    for rotated, label in rotations:
        gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )
        if len(faces) > 0:
            return crop_with_padding(rotated, faces), label

    return None, "no_face"

# -------------------------
# Aspect ratio
# -------------------------

def enforce_aspect_ratio(img, aspect=PASSPORT_ASPECT):
    h, w = img.shape[:2]
    current = w / h

    if current > aspect:
        new_w = int(h * aspect)
        x = (w - new_w) // 2
        return img[:, x:x + new_w]
    else:
        new_h = int(w / aspect)
        y = (h - new_h) // 2
        return img[y:y + new_h, :]

def upscale_to_passport_size(img):
    return cv2.resize(
        img,
        (PASSPORT_WIDTH, PASSPORT_HEIGHT),
        interpolation=cv2.INTER_CUBIC
    )

# -------------------------
# Compression
# -------------------------

def compress_under_90kb(pil_img, save_path):
    low, high = 70, 98   # IMPORTANT: don't allow very low quality
    best = low

    while low <= high:
        mid = (low + high) // 2
        pil_img.save(
            save_path,
            "JPEG",
            quality=mid,
            subsampling=0,  # CRITICAL
            optimize=True
        )
        size_kb = os.path.getsize(save_path) / 1024

        if size_kb <= MAX_PHOTO_SIZE_KB:
            best = mid
            low = mid + 1
        else:
            high = mid - 1

    pil_img.save(
        save_path,
        "JPEG",
        quality=best,
        subsampling=0,
        optimize=True
    )

    return best


# -------------------------
# Main processing
# -------------------------

def process_form(image_path, student_metadata):
    os.makedirs("output/forms", exist_ok=True)
    os.makedirs("output/photos", exist_ok=True)
    os.makedirs("output/metadata", exist_ok=True)

    filename = os.path.splitext(os.path.basename(image_path))[0]

    # Load + normalize
    img = load_image_correct_orientation(image_path)
    img = normalize_image(img)

    # Diagnostic only
    severity = perspective_severity_score(img)

    # Save normalized form
    form_path = f"output/forms/{filename}_form.jpg"
    cv2.imwrite(form_path, img)

    # ROI crop
    roi = crop_fixed_roi(img)

    # Face refinement
    refined, orientation = refine_with_face_detection(roi)

    if refined is not None:
        photo = refined
        method = f"face_refined_{orientation}"
    else:
        photo = roi
        method = "roi_only"

    # Aspect + compression
    photo = enforce_aspect_ratio(photo)
    photo = upscale_to_passport_size(photo)
    pil_photo = Image.fromarray(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
    photo_path = f"output/photos/{filename}_photo.jpg"
    quality = compress_under_90kb(pil_photo, photo_path)

    # Metadata
    metadata = {
        "student": student_metadata,
        "status": "PROCESSED",
        "perspective_severity": round(severity, 3),
        "source_form": form_path,
        "extracted_photo": photo_path,
        "final_size_kb": round(os.path.getsize(photo_path) / 1024, 2),
        "jpeg_quality": quality,
        "extraction_method": method
    }

    with open(f"output/metadata/{filename}.json", "w") as f:
        json.dump(metadata, f, indent=4)

    return metadata

# -------------------------
# Batch runner
# -------------------------

if __name__ == "__main__":
    sample_metadata = {
        "name": "Sample Student",
        "enrollment_no": "NIELIT2026XXXX",
        "center": "NIELIT Prayagraj"
    }

    input_dir = "dataSet/input_forms"

    for img_name in sorted(os.listdir(input_dir)):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        print("Processing:", img_name)
        process_form(os.path.join(input_dir, img_name), sample_metadata)
