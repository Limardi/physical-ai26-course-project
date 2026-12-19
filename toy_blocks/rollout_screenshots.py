"""Rollout screenshot strips: N evenly spaced front-camera frames per video, one row per video.

usage: python toy_blocks/rollout_screenshots.py OUT.png N "LABEL=VIDEO.mp4" [...]
Videos come from toy_blocks/rollout_video.py (front camera left half, wrist camera right half).
"""
import sys
import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def frames(path, n):
    with av.open(path) as c:
        imgs = [(f.time, f.to_ndarray(format="rgb24")) for f in c.decode(video=0)]
    picks = [imgs[round(i * (len(imgs) - 1) / (n - 1))] for i in range(n)]
    return [(t, im[:, : im.shape[1] // 2]) for t, im in picks]  # front camera only


out, n = sys.argv[1], int(sys.argv[2])
rows = [a.replace("\\n", "\n").split("=", 1) for a in sys.argv[3:]]  # "\n" in a label = line break
fig, axes = plt.subplots(len(rows), n, figsize=(2.6 * n, 2.2 * len(rows)), squeeze=False)
for r, (label, path) in enumerate(rows):
    for c, (t, im) in enumerate(frames(path, n)):
        ax = axes[r][c]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"t = {t:.0f} s", fontsize=9)
        if c == 0:
            ax.set_ylabel(label, fontsize=9)
fig.tight_layout(); fig.savefig(out, dpi=130)
print("saved", out)
