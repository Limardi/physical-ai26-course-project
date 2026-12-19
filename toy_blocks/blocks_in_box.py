"""Count blocks inside the storage box in each rollout video's last front-camera frame (colour masks)."""
import sys, json, glob, os
import av, numpy as np

BOX = (400, 545, 225, 340)  # x0, x1, y0, y1 of the storage box in the 640x480 front view

def last_frame(path):
    with av.open(path) as c:
        s = c.streams.video[0]
        frame = None
        c.seek(max(0, int((s.duration or 0) * 0.98)), stream=s, any_frame=False, backward=True)
        for f in c.decode(s):
            frame = f
        return frame.to_ndarray(format="rgb24")

def masks(img):
    r, g, b = [img[..., i].astype(int) for i in range(3)]
    return {
        "green": (g > 120) & (g > r + 50) & (g > b + 50),
        "red": (r > 120) & (r > g + 50) & (r > b + 40),
        "blue": (b > 110) & (b > g + 30) & (b > r - 10) & (r < 200),
    }

def analyse(path):
    img = last_frame(path)
    front = img[:, : img.shape[1] // 2]
    x0, x1, y0, y1 = BOX
    out = {}
    for name, m in masks(front).items():
        total = int(m.sum()); inside = int(m[y0:y1, x0:x1].sum())
        out[name] = (inside, total)
    return out

if __name__ == "__main__":
    for p in sys.argv[1:]:
        res = analyse(p)
        n_in = sum(1 for k, (i, t) in res.items() if t > 0 and i / t > 0.5)
        print(os.path.basename(p), n_in, json.dumps(res))
