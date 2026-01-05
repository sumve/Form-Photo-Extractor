import cv2
import numpy as np

def normalize_image(img, target_width=2480):
    h, w = img.shape[:2]
    scale = target_width / w
    new_h = int(h * scale)
    img = cv2.resize(img, (target_width, new_h))
    return img

def crop_fixed_roi(img, roi):
    h, w = img.shape[:2]
    x1 = int(w * roi["x_min"])
    x2 = int(w * roi["x_max"])
    y1 = int(h * roi["y_min"])
    y2 = int(h * roi["y_max"])
    return img[y1:y2, x1:x2]

def draw_roi(img, roi):
    h, w = img.shape[:2]
    pt1 = (int(w * roi["x_min"]), int(h * roi["y_min"]))
    pt2 = (int(w * roi["x_max"]), int(h * roi["y_max"]))
    cv2.rectangle(img, pt1, pt2, (0, 255, 0), 3)
    return img

cv2.imwrite("output/crop_test_01.jpg", crop)
