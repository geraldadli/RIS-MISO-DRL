import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 12,
    "font.family": "serif",
    "figure.figsize": (7, 4.5),
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 2.0,
})

# ---------------------------------------------------------------------
# Helper function
# ---------------------------------------------------------------------
def load_results(curves_dir):
    """Load all training curves and result summaries from Learning Curves directory."""
    curves = []
    results_file = None
    for f in os.listdir(curves_dir):
        if f.endswith(".npy") and "_results" not in f:
            curves.append(np.load(os.path.join(curves_dir, f), allow_pickle=True))
        elif "_results" in f:
            results_file = f
    results = np.load(os.path.join(curves_dir, results_file), allow_pickle=True).item() if results_file else None
    return curves, results


# ---------------------------------------------------------------------
# User parameters
# ---------------------------------------------------------------------
EXPERIMENT_DIR = "./Learning Curves/custom"
SAVE_FIGS = True
SAVE_DIR = "./Figures"
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# Load Data
# ---------------------------------------------------------------------
curves, results = load_results(EXPERIMENT_DIR)
if results is None:
    raise FileNotFoundError("❌ No results found. Run main.py with --save_model first.")

# Flatten all instant rewards
rewards = [np.array(ep).flatten() for ep in curves]
rewards = np.concatenate(rewards) if len(rewards) > 0 else np.array([])

# ---------------------------------------------------------------------
# 1️⃣ Learning Curve
# ---------------------------------------------------------------------
if len(rewards) > 0:
    window = max(1, len(rewards) // 100)
    rolling = np.convolve(rewards, np.ones(window)/window, mode='valid')

    plt.figure()
    plt.plot(rolling, label='DDPG (Training Reward)', color='tab:blue')
    plt.xlabel('Time Steps')
    plt.ylabel('Instant Reward')
    plt.title('Learning Curve — RIS-MISO DDPG')
    plt.legend()
    if SAVE_FIGS:
        plt.tight_layout()
        plt.savefig(f"{SAVE_DIR}/learning_curve.png", dpi=300)
    plt.show()

# ---------------------------------------------------------------------
# 2️⃣ Baseline Comparison Bar Plot
# ---------------------------------------------------------------------
labels, means, stds = [], [], []
for key, (m, s) in results.items():
    if m is not None:
        labels.append(key)
        means.append(m)
        stds.append(s)

colors = ['#e74c3c', '#f39c12', '#3498db', '#2ecc71'][:len(labels)]
plt.figure()
plt.bar(labels, means, yerr=stds, color=colors, alpha=0.8, capsize=6)
plt.ylabel('Average Sum Rate (bps/Hz)')
plt.title('Baseline Comparison — RIS-MISO Optimization')
plt.tight_layout()
if SAVE_FIGS:
    plt.savefig(f"{SAVE_DIR}/baseline_comparison.png", dpi=300)
plt.show()

# ---------------------------------------------------------------------
# 3️⃣ Sum Rate Distribution
# ---------------------------------------------------------------------
if len(rewards) > 0:
    plt.figure()
    plt.hist(rewards, bins=30, color='tab:green', alpha=0.75, density=True)
    plt.xlabel('Instantaneous Sum Rate (bps/Hz)')
    plt.ylabel('Density')
    plt.title('Sum Rate Distribution — DDPG Agent')
    plt.tight_layout()
    if SAVE_FIGS:
        plt.savefig(f"{SAVE_DIR}/sumrate_distribution.png", dpi=300)
    plt.show()

# ---------------------------------------------------------------------
# Save numerical summary
# ---------------------------------------------------------------------
summary_table = "\n".join([f"{k:10s}  Mean: {v[0]:.3f}  Std: {v[1]:.3f}" for k, v in results.items()])
with open(f"{SAVE_DIR}/summary.txt", "w") as f:
    f.write(summary_table)
print("\n✅ Figures and summary saved in ./Figures/")
