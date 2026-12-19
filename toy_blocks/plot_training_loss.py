"""Plot ACT training loss from lerobot-train logs (W&B was off; the log has one 'loss:' line per 200 steps).

usage: python toy_blocks/plot_training_loss.py OUT.png NAME=LOG [NAME=LOG ...]
"""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LINE = re.compile(r"step:\S+ smpl:\S+ ep:\S+ epch:([\d.]+) loss:([\d.]+)")
LOG_FREQ = 200  # lerobot-train default log_freq


def read(path):
    rows = LINE.findall(open(path, encoding="utf-8", errors="replace").read())
    assert rows, f"no loss lines in {path}"
    steps = [LOG_FREQ * (i + 1) for i in range(len(rows))]
    return steps, [float(e) for e, _ in rows], [float(l) for _, l in rows]


out, runs = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
for name, path in runs:
    steps, epochs, loss = read(path)
    print(f"{name}: {len(loss)} points, steps {steps[-1]}, passes {epochs[-1]:.2f}, first {loss[0]:.3f}, last {loss[-1]:.3f}, min {min(loss):.3f}")
    ax1.plot(steps, loss, label=name, lw=1)
    ax2.plot(epochs, loss, label=name, lw=1)
for ax, xl in ((ax1, "training step (batch 8)"), (ax2, "passes over the dataset (epochs)")):
    ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_ylabel("training loss (L1 + 10 x KL)")
    ax.grid(True, which="both", alpha=0.3); ax.legend()
ax1.set_title("ACT training loss vs step"); ax2.set_title("ACT training loss vs data passes")
fig.tight_layout(); fig.savefig(out, dpi=150)
print("saved", out)
