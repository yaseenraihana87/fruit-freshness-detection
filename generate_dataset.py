"""
Generates a small synthetic dataset for demo/testing.
For real training, download from Kaggle:
  https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification
"""
import os
import cv2
import numpy as np

CATEGORIES = ["fresh", "rotten"]
SAMPLES_PER_CLASS = 80
IMG_SIZE = (128, 128)
OUT_DIR = "dataset"


def make_fresh_fruit(i):
    img = np.zeros((*IMG_SIZE, 3), dtype=np.uint8)
    # Bright, saturated green/red/orange tones
    hue = np.random.choice([15, 30, 60, 120])  # orange, yellow, green, lime
    img[:] = cv2.cvtColor(
        np.uint8([[[hue, 200 + np.random.randint(30), 180 + np.random.randint(40)]]]),
        cv2.COLOR_HSV2BGR
    )[0][0]
    # Add circular shape (fruit silhouette)
    cx, cy = IMG_SIZE[0]//2, IMG_SIZE[1]//2
    r = 45 + np.random.randint(10)
    cv2.circle(img, (cx, cy), r, tuple(img[cx, cy].tolist()), -1)
    # Smooth skin texture
    img = cv2.GaussianBlur(img, (5, 5), 2)
    noise = np.random.randint(0, 15, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    return img


def make_rotten_fruit(i):
    img = np.zeros((*IMG_SIZE, 3), dtype=np.uint8)
    # Dark, desaturated brownish tones
    hue = np.random.choice([10, 20, 25])
    sat = np.random.randint(60, 120)
    val = np.random.randint(60, 110)
    img[:] = cv2.cvtColor(
        np.uint8([[[hue, sat, val]]]),
        cv2.COLOR_HSV2BGR
    )[0][0]
    cx, cy = IMG_SIZE[0]//2, IMG_SIZE[1]//2
    r = 45 + np.random.randint(10)
    cv2.circle(img, (cx, cy), r, tuple(img[cx, cy].tolist()), -1)
    # Heavy noise = texture of rot
    noise = np.random.randint(0, 60, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    # Dark spots
    for _ in range(np.random.randint(3, 8)):
        sx = np.random.randint(cx - r, cx + r)
        sy = np.random.randint(cy - r, cy + r)
        sr = np.random.randint(4, 12)
        cv2.circle(img, (sx, sy), sr, (10, 10, 10), -1)
    img = cv2.GaussianBlur(img, (3, 3), 1)
    return img


def generate():
    for cat in CATEGORIES:
        path = os.path.join(OUT_DIR, cat)
        os.makedirs(path, exist_ok=True)
        for i in range(SAMPLES_PER_CLASS):
            img = make_fresh_fruit(i) if cat == "fresh" else make_rotten_fruit(i)
            cv2.imwrite(os.path.join(path, f"{cat}_{i:04d}.jpg"), img)
    print(f"Generated {SAMPLES_PER_CLASS * 2} synthetic images in '{OUT_DIR}/'")
    print("TIP: Replace with real Kaggle data for better accuracy.")
    print("     https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification")


if __name__ == "__main__":
    generate()