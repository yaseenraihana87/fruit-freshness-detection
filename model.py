import os
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings("ignore")

IMG_SIZE = (128, 128)
MODEL_PATH = "fruit_model.pkl"
SCALER_PATH = "scaler.pkl"


def preprocess(img):
    img = cv2.resize(img, IMG_SIZE)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def extract_features(img):
    img = preprocess(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # HSV color histogram (dominant color info)
    h_hist = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [32], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [32], [0, 256]).flatten()

    # Texture via Laplacian variance
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Mean & std of each BGR channel
    mean_std = np.concatenate([img[:, :, c].flatten() for c in range(3)])
    chan_stats = np.array([mean_std[i::3].mean() for i in range(3)] +
                          [mean_std[i::3].std() for i in range(3)])

    features = np.concatenate([h_hist, s_hist, v_hist, [lap_var], chan_stats])
    return features / (features.max() + 1e-7)


def load_dataset(data_dir):
    X, y = [], []
    label_map = {}
    idx = 0
    for label in sorted(os.listdir(data_dir)):
        folder = os.path.join(data_dir, label)
        if not os.path.isdir(folder):
            continue
        label_map[label] = idx
        for fname in os.listdir(folder):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img = cv2.imread(os.path.join(folder, fname))
            if img is None:
                continue
            X.append(extract_features(img))
            y.append(idx)
        idx += 1
    return np.array(X), np.array(y), label_map


def train(data_dir):
    print("Loading dataset...")
    X, y, label_map = load_dataset(data_dir)
    print(f"Loaded {len(X)} samples | Labels: {label_map}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=list(label_map.keys()))

    joblib.dump(clf, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(label_map, "label_map.pkl")

    print(f"\nAccuracy: {acc * 100:.2f}%")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report:\n{report}")

    return acc, cm, label_map


def predict(img_array):
    clf = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_map = joblib.load("label_map.pkl")
    inv_map = {v: k for k, v in label_map.items()}

    feat = extract_features(img_array).reshape(1, -1)
    feat = scaler.transform(feat)
    pred = clf.predict(feat)[0]
    proba = clf.predict_proba(feat)[0]

    return inv_map[pred], proba, inv_map