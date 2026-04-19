"""
train_evaluate.py — Run this to train the model from the command line.
Usage: python train_evaluate.py
"""
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from model import train, load_dataset, MODEL_PATH

def plot_confusion_matrix(cm, labels, out="confusion_matrix.png"):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Saved confusion matrix → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset", help="Dataset directory")
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"Dataset not found at '{args.data}'. Generating synthetic data...")
        import generate_dataset
        generate_dataset.generate()

    acc, cm, label_map = train(args.data)
    labels = sorted(label_map.keys(), key=lambda k: label_map[k])
    plot_confusion_matrix(cm, labels)
    print(f"\n✅ Model saved to: {MODEL_PATH}")
    print("   Run the UI with: streamlit run app.py")