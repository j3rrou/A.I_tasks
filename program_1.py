"""
MNIST Digit Classifier — Distinguishing Digits 0–9
====================================================
Uses sklearn's built-in Digits dataset (subset of MNIST, 8×8 px images).
Trains three classifiers and compares them:
  • Random Forest
  • Support Vector Machine (RBF kernel)
  • Neural Network (MLP)

To switch to full MNIST (28×28), see the note at the bottom.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score
)
import warnings, os
warnings.filterwarnings('ignore')

# ── Output folder — saves plots to your Downloads folder ──────
OUTPUT_DIR = os.path.join(os.path.expanduser("~"), "Downloads", "mnist_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def out(filename):
    return os.path.join(OUTPUT_DIR, filename)

# ───────────────────────────────────────────────────────────────
# 1. LOAD & PREPARE DATA
# ───────────────────────────────────────────────────────────────
print("=" * 62)
print("        MNIST DIGIT CLASSIFIER  (0 – 9)")
print("=" * 62)

print("\n[1/4] Loading dataset...")
digits = load_digits()
X = digits.data          # (1797, 64) — each row is a flattened 8×8 image
y = digits.target        # labels 0–9

print(f"  Total samples  : {len(X):,}")
print(f"  Features       : {X.shape[1]}  (8×8 pixels, flattened)")
print(f"  Classes        : {np.unique(y)}")
print(f"  Samples/class  : {[int(np.sum(y==d)) for d in range(10)]}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
Xtr_sc = scaler.fit_transform(X_train)
Xte_sc = scaler.transform(X_test)

print(f"\n  Train : {len(X_train):,}  |  Test : {len(X_test):,}")

# ───────────────────────────────────────────────────────────────
# 2. DEFINE CLASSIFIERS
# ───────────────────────────────────────────────────────────────
print("\n[2/4] Defining classifiers...")

classifiers = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1
    ),
    "SVM (RBF)": SVC(
        kernel='rbf', C=10, gamma='scale', probability=True, random_state=42
    ),
    "Neural Network (MLP)": MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation='relu', solver='adam',
        max_iter=300, random_state=42,
        early_stopping=True, validation_fraction=0.1,
    ),
}

# ───────────────────────────────────────────────────────────────
# 3. TRAIN & EVALUATE
# ───────────────────────────────────────────────────────────────
print("\n[3/4] Training and evaluating models...\n")

results   = {}
cms       = {}
cv_scores = {}

for name, clf in classifiers.items():
    print(f"  ▶  {name} ...")
    clf.fit(Xtr_sc, y_train)
    y_pred = clf.predict(Xte_sc)
    acc    = accuracy_score(y_test, y_pred)
    cv     = cross_val_score(clf, scaler.transform(X), y, cv=5,
                             scoring='accuracy', n_jobs=-1)
    results[name]   = (acc, y_pred)
    cms[name]       = confusion_matrix(y_test, y_pred)
    cv_scores[name] = cv
    print(f"      Test Acc: {acc*100:.2f}%   |   CV: {cv.mean()*100:.2f}% ± {cv.std()*100:.2f}%")

best_name = max(results, key=lambda k: results[k][0])
print(f"\n  Best model: {best_name}  ({results[best_name][0]*100:.2f}%)")

# ───────────────────────────────────────────────────────────────
# 4. VISUALISE
# ───────────────────────────────────────────────────────────────
print("\n[4/4] Generating visualisations...")

DARK_BG  = '#0d0d1a'
PANEL_BG = '#16162a'
TEXT     = '#e0e0ff'
MUTED    = '#8888aa'
GOLD     = '#f7c948'
GRAD     = plt.cm.plasma

def dark_ax(ax):
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=MUTED)
    ax.spines[:].set_color('#333355')

# ── Plot 1: Sample digit images ───────────────────────────────
fig1, axes = plt.subplots(2, 10, figsize=(14, 3.5))
fig1.patch.set_facecolor(DARK_BG)
fig1.suptitle('Sample Images from Dataset — One per Digit (0–9)',
              color=TEXT, fontsize=13, fontweight='bold', y=1.02)
for row in range(2):
    for d in range(10):
        ax = axes[row, d]
        idx = np.where(y == d)[0][row]
        ax.imshow(digits.images[idx], cmap='inferno', interpolation='nearest')
        ax.axis('off')
        if row == 0:
            ax.set_title(str(d), color=GOLD, fontsize=11, fontweight='bold', pad=3)
fig1.tight_layout()
fig1.savefig(out('1_sample_digits.png'), dpi=150, bbox_inches='tight', facecolor=DARK_BG)
print(f"  Saved → {out('1_sample_digits.png')}")

# ── Plot 2: Model comparison ──────────────────────────────────
fig2, ax = plt.subplots(figsize=(10, 5))
fig2.patch.set_facecolor(DARK_BG); dark_ax(ax)
names  = list(results.keys())
accs   = [results[n][0]*100 for n in names]
cvs    = [cv_scores[n].mean()*100 for n in names]
errs   = [cv_scores[n].std()*100  for n in names]
x      = np.arange(len(names)); w = 0.35
c_test = [GRAD(v) for v in [0.3, 0.6, 0.85]]
c_cv   = [GRAD(v) for v in [0.15, 0.45, 0.70]]
b1 = ax.bar(x-w/2, accs, w, color=c_test, label='Test Accuracy', zorder=3)
b2 = ax.bar(x+w/2, cvs,  w, color=c_cv,  label='CV Accuracy (5-fold)', zorder=3,
            yerr=errs, capsize=4, error_kw=dict(ecolor=MUTED, elinewidth=1.5))
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.2,
                f'{h:.1f}%', ha='center', va='bottom', fontsize=8.5, color=TEXT)
ax.set_xticks(x); ax.set_xticklabels(names, color=TEXT, fontsize=10)
ax.set_ylim(90, 103); ax.set_ylabel('Accuracy (%)', color=MUTED)
ax.set_title('Model Comparison: Test vs Cross-Validation Accuracy',
             color=TEXT, fontsize=13, fontweight='bold')
ax.grid(axis='y', color='#222240', zorder=0)
ax.legend(facecolor=PANEL_BG, labelcolor=TEXT, fontsize=10)
fig2.tight_layout()
fig2.savefig(out('2_model_comparison.png'), dpi=150, bbox_inches='tight', facecolor=DARK_BG)
print(f"  Saved → {out('2_model_comparison.png')}")

# ── Plot 3: Confusion matrix for best model ───────────────────
fig3, ax = plt.subplots(figsize=(8, 7))
fig3.patch.set_facecolor(DARK_BG); dark_ax(ax)
cm = cms[best_name]
im = ax.imshow(cm, cmap='YlOrRd')
cbar = fig3.colorbar(im, ax=ax); cbar.ax.tick_params(colors=MUTED)
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xticklabels(range(10), color=MUTED)
ax.set_yticklabels(range(10), color=MUTED)
ax.set_xlabel('Predicted Label', color=TEXT, fontsize=11)
ax.set_ylabel('True Label',      color=TEXT, fontsize=11)
ax.set_title(f'Confusion Matrix — {best_name}\n(Acc: {results[best_name][0]*100:.2f}%)',
             color=TEXT, fontsize=13, fontweight='bold')
thresh = cm.max() / 2
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i,j], ha='center', va='center', fontsize=9,
                color='white' if cm[i,j] < thresh else '#111')
fig3.tight_layout()
fig3.savefig(out('3_confusion_matrix.png'), dpi=150, bbox_inches='tight', facecolor=DARK_BG)
print(f"  Saved → {out('3_confusion_matrix.png')}")

# ── Plot 4: Per-digit accuracy ────────────────────────────────
y_pred_best = results[best_name][1]
per_digit   = [accuracy_score(y_test[y_test==d], y_pred_best[y_test==d])*100
               for d in range(10)]
fig4, ax = plt.subplots(figsize=(11, 5))
fig4.patch.set_facecolor(DARK_BG); dark_ax(ax)
bars = ax.bar(range(10), per_digit, color=GRAD(np.linspace(0.2,0.9,10)),
              width=0.65, zorder=3)
ax.axhline(results[best_name][0]*100, color=GOLD, lw=1.5, ls='--',
           label=f'Overall {results[best_name][0]*100:.2f}%', zorder=4)
for bar, val in zip(bars, per_digit):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            f'{val:.1f}%', ha='center', va='bottom', fontsize=9, color=TEXT)
ax.set_xticks(range(10))
ax.set_xticklabels([f'Digit {d}' for d in range(10)], color=MUTED, fontsize=10)
ax.set_ylim(85, 103); ax.set_ylabel('Accuracy (%)', color=MUTED)
ax.set_title(f'Per-Digit Accuracy — {best_name}',
             color=TEXT, fontsize=13, fontweight='bold')
ax.grid(axis='y', color='#222240', zorder=0)
ax.legend(facecolor=PANEL_BG, labelcolor=TEXT)
fig4.tight_layout()
fig4.savefig(out('4_per_digit_accuracy.png'), dpi=150, bbox_inches='tight', facecolor=DARK_BG)
print(f"  Saved → {out('4_per_digit_accuracy.png')}")

# ── Plot 5: Misclassified examples ────────────────────────────
wrong_idx = np.where(y_pred_best != y_test)[0]
n_show    = min(20, len(wrong_idx))
rng       = np.random.default_rng(0)
chosen    = rng.choice(wrong_idx, n_show, replace=False)

fig5, axes = plt.subplots(2, 10, figsize=(14, 3.5))
fig5.patch.set_facecolor(DARK_BG)
fig5.suptitle('Misclassified Samples  (true → predicted)',
              color=TEXT, fontsize=12, fontweight='bold', y=1.02)
for i, idx in enumerate(chosen):
    ax = axes[i//10, i%10]
    ax.imshow(X_test[idx].reshape(8,8), cmap='inferno', interpolation='nearest')
    ax.axis('off')
    ax.set_title(f'{y_test[idx]}→{y_pred_best[idx]}', color='#f77e7e',
                 fontsize=9, pad=2)
fig5.tight_layout()
fig5.savefig(out('5_misclassified.png'), dpi=150, bbox_inches='tight', facecolor=DARK_BG)
print(f"  Saved → {out('5_misclassified.png')}")

# ── Summary ───────────────────────────────────────────────────
print("\n" + "=" * 62)
print(f"  BEST MODEL  : {best_name}")
print(f"  TEST ACC    : {results[best_name][0]*100:.2f}%")
print(f"  CV ACC      : {cv_scores[best_name].mean()*100:.2f}%"
      f" ± {cv_scores[best_name].std()*100:.2f}%")
print("=" * 62)
print("\nClassification Report (best model):")
print(classification_report(y_test, y_pred_best,
                             target_names=[str(d) for d in range(10)]))

print(f"\n  All output files saved to:\n  {OUTPUT_DIR}")

# ─────────────────────────────────────────────────────────────
# HOW TO UPGRADE TO FULL MNIST (28×28, 70,000 samples)
# ─────────────────────────────────────────────────────────────
# Replace the load_digits() block with:
#
#   import tensorflow as tf
#   (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
#   X_train = x_train.reshape(-1, 784) / 255.0
#   X_test  = x_test.reshape(-1, 784)  / 255.0
#
# For best results on full MNIST, use a CNN instead of sklearn estimators:
#
#   model = tf.keras.Sequential([
#       tf.keras.layers.Conv2D(32, 3, activation='relu', input_shape=(28,28,1)),
#       tf.keras.layers.MaxPooling2D(),
#       tf.keras.layers.Conv2D(64, 3, activation='relu'),
#       tf.keras.layers.MaxPooling2D(),
#       tf.keras.layers.Flatten(),
#       tf.keras.layers.Dense(128, activation='relu'),
#       tf.keras.layers.Dense(10, activation='softmax'),
#   ])
#   model.compile(optimizer='adam',
#                 loss='sparse_categorical_crossentropy',
#                 metrics=['accuracy'])
#   model.fit(x_train[...,None]/255.0, y_train, epochs=10,
#             validation_split=0.1)
#   # Expected accuracy: ~99.5%