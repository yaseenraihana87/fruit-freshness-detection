import streamlit as st
import cv2
import numpy as np
from PIL import Image
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from model import extract_features, preprocess, train, MODEL_PATH, SCALER_PATH

st.set_page_config(
    page_title="FruitScan — Freshness Detector",
    page_icon="🍎",
    layout="wide",
)

# ── Styles ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.main { background: #0f0f0f; }
[data-testid="stAppViewContainer"] { background: #0f0f0f; }
[data-testid="stSidebar"] { background: #161616; border-right: 1px solid #2a2a2a; }

h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    color: #f0f0f0;
    letter-spacing: -1px;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}
.hero-sub {
    font-size: 1rem;
    color: #666;
    font-weight: 300;
    margin-bottom: 2rem;
}
.accent { color: #a8ff78; }

.result-card {
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin-top: 1rem;
}
.result-fresh {
    background: linear-gradient(135deg, #0d2818, #1a4a2e);
    border: 1px solid #2d7a47;
}
.result-rotten {
    background: linear-gradient(135deg, #2a1000, #4a1e00);
    border: 1px solid #8b3a00;
}
.result-label {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    margin-bottom: 0.3rem;
}
.label-fresh { color: #a8ff78; }
.label-rotten { color: #ff8c42; }
.result-conf {
    font-size: 0.9rem;
    color: #888;
    text-transform: uppercase;
    letter-spacing: 2px;
}

.metric-box {
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 12px;
    padding: 1.2rem 1rem;
    text-align: center;
}
.metric-val {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #a8ff78;
}
.metric-lbl {
    font-size: 0.75rem;
    color: #555;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 0.2rem;
}

.step-badge {
    display: inline-block;
    background: #1e1e1e;
    border: 1px solid #2a2a2a;
    border-radius: 8px;
    padding: 0.3rem 0.8rem;
    font-size: 0.75rem;
    color: #a8ff78;
    font-family: 'Syne', sans-serif;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.info-panel {
    background: #141414;
    border: 1px solid #222;
    border-radius: 12px;
    padding: 1.2rem;
    margin-top: 0.5rem;
    color: #888;
    font-size: 0.85rem;
    line-height: 1.6;
}
stFileUploader { background: #1a1a1a !important; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ─────────────────────────────────────────────────────────────────
def pil_to_cv2(pil_img):
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def render_processed_views(img_bgr):
    resized = cv2.resize(img_bgr, (128, 128))
    blurred = cv2.GaussianBlur(resized, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    fig, axes = plt.subplots(1, 4, figsize=(10, 2.5), facecolor="#0f0f0f")
    titles = ["Resized", "Blurred", "HSV", "Edges"]
    imgs = [
        cv2.cvtColor(resized, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB),
        hsv,
        edges
    ]
    cmaps = [None, None, None, "gray"]
    for ax, im, t, cm in zip(axes, imgs, titles, cmaps):
        ax.imshow(im, cmap=cm)
        ax.set_title(t, color="#666", fontsize=8, pad=4)
        ax.axis("off")
    plt.tight_layout(pad=0.5)
    return fig


def render_color_histogram(img_bgr):
    img = cv2.resize(img_bgr, (128, 128))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    fig, ax = plt.subplots(figsize=(5, 2.5), facecolor="#141414")
    ax.set_facecolor("#141414")
    colors = [("#a8ff78", "Hue"), ("#78c8ff", "Saturation"), ("#ffdd78", "Value")]
    for i, (color, label) in enumerate(colors):
        hist = cv2.calcHist([hsv], [i], None, [32], [0, 256 if i > 0 else 180]).flatten()
        hist = hist / hist.max()
        ax.plot(hist, color=color, linewidth=1.5, label=label)
    ax.legend(fontsize=7, facecolor="#1a1a1a", edgecolor="#333", labelcolor="white")
    ax.set_xlabel("Bin", color="#555", fontsize=8)
    ax.set_ylabel("Norm. Freq", color="#555", fontsize=8)
    ax.tick_params(colors="#444", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a2a")
    plt.tight_layout()
    return fig


def render_confusion_matrix(cm, labels):
    fig, ax = plt.subplots(figsize=(3.5, 3), facecolor="#141414")
    ax.set_facecolor("#141414")
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, color="#aaa", fontsize=9)
    ax.set_yticklabels(labels, color="#aaa", fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted", color="#666", fontsize=8)
    ax.set_ylabel("Actual", color="#666", fontsize=8)
    ax.tick_params(colors="#444")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a2a")
    plt.tight_layout()
    return fig


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="hero-title" style="font-size:1.6rem">⚙️ Controls</p>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<div class="step-badge">Step 1 · Dataset</div>', unsafe_allow_html=True)
    data_dir = st.text_input("Dataset folder path", value="dataset",
                              help="Folder with 'fresh/' and 'rotten/' subfolders")
    generate_btn = st.button("🌱 Generate Synthetic Data", use_container_width=True)
    st.markdown('<div class="info-panel">For real results, download from <b style="color:#a8ff78">Kaggle</b>:<br>sriramr/fruits-fresh-and-rotten-for-classification<br>Place as <code>dataset/fresh/</code> and <code>dataset/rotten/</code></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="step-badge">Step 2 · Train</div>', unsafe_allow_html=True)
    train_btn = st.button("🚀 Train Model", use_container_width=True, type="primary")

    if "accuracy" in st.session_state:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="metric-box"><div class="metric-val">{st.session_state.accuracy:.1f}%</div><div class="metric-lbl">Model Accuracy</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="info-panel" style="font-size:0.75rem;color:#444">RandomForest · HSV + Texture + Shape · scikit-learn</div>', unsafe_allow_html=True)


# ── Dataset Generation ───────────────────────────────────────────────────────
if generate_btn:
    with st.spinner("Growing synthetic fruit..."):
        import generate_dataset
        generate_dataset.generate()
    st.success("✅ Synthetic dataset created in `dataset/`")


# ── Training ─────────────────────────────────────────────────────────────────
if train_btn:
    if not os.path.exists(data_dir):
        st.error(f"Dataset folder `{data_dir}` not found. Generate synthetic data first.")
    else:
        with st.spinner("Training Random Forest..."):
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import confusion_matrix, accuracy_score
            import model as M

            X, y, label_map = M.load_dataset(data_dir)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y)

            from sklearn.preprocessing import StandardScaler
            from sklearn.ensemble import RandomForestClassifier
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_train)
            X_te = scaler.transform(X_test)
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(X_tr, y_train)
            y_pred = clf.predict(X_te)

            acc = accuracy_score(y_test, y_pred) * 100
            cm = confusion_matrix(y_test, y_pred)

            joblib.dump(clf, MODEL_PATH)
            joblib.dump(scaler, SCALER_PATH)
            joblib.dump(label_map, "label_map.pkl")

            st.session_state.accuracy = acc
            st.session_state.cm = cm
            st.session_state.label_map = label_map

        st.success(f"✅ Model trained! Accuracy: **{acc:.1f}%**")
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown('<p style="color:#888;font-size:0.85rem;text-transform:uppercase;letter-spacing:1px">Confusion Matrix</p>', unsafe_allow_html=True)
            labels = sorted(label_map.keys(), key=lambda k: label_map[k])
            fig_cm = render_confusion_matrix(cm, labels)
            st.pyplot(fig_cm, use_container_width=False)
        with col2:
            st.markdown('<p style="color:#888;font-size:0.85rem;text-transform:uppercase;letter-spacing:1px">Metrics</p>', unsafe_allow_html=True)
            from sklearn.metrics import classification_report
            report = classification_report(y_test, y_pred,
                                           target_names=labels, output_dict=True)
            for lbl in labels:
                m = report[lbl]
                st.markdown(f"""
                <div class="metric-box" style="margin-bottom:0.5rem">
                  <div style="color:#ccc;font-family:'Syne',sans-serif;font-size:1rem;text-transform:capitalize">{lbl}</div>
                  <div style="color:#666;font-size:0.75rem;margin-top:0.3rem">
                    P: <b style="color:#a8ff78">{m['precision']:.2f}</b> &nbsp;
                    R: <b style="color:#78c8ff">{m['recall']:.2f}</b> &nbsp;
                    F1: <b style="color:#ffdd78">{m['f1-score']:.2f}</b>
                  </div>
                </div>""", unsafe_allow_html=True)


# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom:2rem">
  <div class="hero-title">🍎 Fruit<span class="accent">Scan</span></div>
  <div class="hero-sub">Computer Vision · OpenCV · Random Forest · Feature Engineering</div>
</div>
""", unsafe_allow_html=True)


# ── Predict Section ───────────────────────────────────────────────────────────
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown('<div class="step-badge">Step 3 · Predict</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload a fruit image", type=["jpg", "jpeg", "png"])

    if uploaded:
        pil_img = Image.open(uploaded)
        st.image(pil_img, caption="Original Image", use_container_width=True)

        img_bgr = pil_to_cv2(pil_img)
        st.markdown('<p style="color:#555;font-size:0.8rem;text-transform:uppercase;letter-spacing:1px;margin-top:1rem">OpenCV Processing Pipeline</p>', unsafe_allow_html=True)
        fig_proc = render_processed_views(img_bgr)
        st.pyplot(fig_proc, use_container_width=True)

        st.markdown('<p style="color:#555;font-size:0.8rem;text-transform:uppercase;letter-spacing:1px;margin-top:0.5rem">HSV Color Histogram</p>', unsafe_allow_html=True)
        fig_hist = render_color_histogram(img_bgr)
        st.pyplot(fig_hist, use_container_width=True)

with col_result:
    if uploaded:
        if not os.path.exists(MODEL_PATH):
            st.markdown("""
            <div class="info-panel" style="margin-top:4rem;text-align:center">
                <div style="font-size:2rem">🤖</div>
                <div style="color:#666;margin-top:0.5rem">Train the model first using the sidebar</div>
            </div>""", unsafe_allow_html=True)
        else:
            from model import predict
            label, proba, inv_map = predict(img_bgr)
            conf = max(proba) * 100
            is_fresh = "fresh" in label.lower()

            card_cls = "result-fresh" if is_fresh else "result-rotten"
            label_cls = "label-fresh" if is_fresh else "label-rotten"
            emoji = "✅" if is_fresh else "⚠️"

            st.markdown(f"""
            <div class="result-card {card_cls}">
                <div style="font-size:3rem">{emoji}</div>
                <div class="result-label {label_cls}">{label.upper()}</div>
                <div class="result-conf">Confidence: {conf:.1f}%</div>
            </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            # Probability bars
            st.markdown('<p style="color:#555;font-size:0.8rem;text-transform:uppercase;letter-spacing:1px">Class Probabilities</p>', unsafe_allow_html=True)
            for i, p in enumerate(proba):
                lbl = inv_map[i].capitalize()
                pct = p * 100
                bar_color = "#a8ff78" if "fresh" in lbl.lower() else "#ff8c42"
                st.markdown(f"""
                <div style="margin-bottom:0.8rem">
                  <div style="display:flex;justify-content:space-between;color:#888;font-size:0.8rem;margin-bottom:0.3rem">
                    <span>{lbl}</span><span>{pct:.1f}%</span>
                  </div>
                  <div style="background:#1e1e1e;border-radius:6px;height:8px;overflow:hidden">
                    <div style="width:{pct:.1f}%;background:{bar_color};height:100%;border-radius:6px;transition:width 0.3s"></div>
                  </div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<p style="color:#555;font-size:0.8rem;text-transform:uppercase;letter-spacing:1px">Feature Summary</p>', unsafe_allow_html=True)
            img_p = preprocess(img_bgr)
            hsv = cv2.cvtColor(img_p, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(img_p, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_64F).var()

            c1, c2, c3 = st.columns(3)
            c1.markdown(f'<div class="metric-box"><div class="metric-val" style="font-size:1.3rem">{hsv[:,:,0].mean():.0f}°</div><div class="metric-lbl">Avg Hue</div></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="metric-box"><div class="metric-val" style="font-size:1.3rem">{hsv[:,:,1].mean():.0f}</div><div class="metric-lbl">Saturation</div></div>', unsafe_allow_html=True)
            c3.markdown(f'<div class="metric-box"><div class="metric-val" style="font-size:1.3rem">{lap:.0f}</div><div class="metric-lbl">Texture</div></div>', unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style="height:300px;display:flex;flex-direction:column;align-items:center;justify-content:center;border:1px dashed #2a2a2a;border-radius:16px;color:#333">
            <div style="font-size:3rem">🍊</div>
            <div style="font-family:'Syne',sans-serif;font-size:1rem;color:#3a3a3a;margin-top:0.5rem">Upload a fruit image to begin</div>
        </div>""", unsafe_allow_html=True)