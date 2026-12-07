"""Make a dark-mode logo from the light one.
- The white background becomes transparent. Each pixel's coverage comes from the closest
  logo colour it blends with white, and its own colour is unmixed exactly, so the logo looks as before.
- "pantala" (the wordmark left of ".io") becomes a light tint; the dragonfly and ".io" keep their greens."""
import sys
from PIL import Image
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
img = np.asarray(Image.open(src).convert("RGB")).astype(float)
H, Wd, _ = img.shape
W = np.array([254.0, 254, 254])

solid = np.linalg.norm(W - img, axis=2) > 200
px = img[solid]
rng = np.random.default_rng(0)
C = px[rng.choice(len(px), 8, replace=False)]
for _ in range(30):
    lab = ((px[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
    C = np.array([px[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(len(C))])

flat = img.reshape(-1, 3)
D, V = W - C, W - flat
a = np.clip((V @ D.T) / (D ** 2).sum(1), 0, 1)
err = np.linalg.norm(V[:, None, :] - a[..., None] * D[None], axis=2)
k = err.argmin(1)
alpha = a[np.arange(len(flat)), k]
# A pixel no single logo colour explains (an edge across two colours) gets the least
# coverage that still unmixes to a valid colour (GIMP's colour-to-alpha).
odd = err[np.arange(len(flat)), k] > 18
alpha[odd] = (V[odd] / W).max(1)
# Near-white pixels are background, including the source WebP's cyan ringing just
# outside the shapes, e.g. (232, 255, 249), which would otherwise draw a light outline.
alpha[np.linalg.norm(V, axis=1) < 30] = 0
alpha = np.maximum(alpha, (np.linalg.norm(V, axis=1) > 120))   # anything clearly not white stays opaque
safe = np.where(alpha > 0, alpha, 1)[:, None]
colour = np.clip(W - V / safe, 0, 255)                # exact unmix of p = a*c + (1-a)*W

# "pantala": wordmark rows, left of where ".io"'s green begins.
rows, cols = np.divmod(np.arange(len(flat)), Wd)
word = rows >= 525
# The last dark column of "pantala" is 829 and ".io" begins at 847 in the 1200x800 source.
colour[word & (cols < 838)] = [232, 238, 234]

out = np.dstack([colour.reshape(H, Wd, 3), (alpha * 255).reshape(H, Wd)])
Image.fromarray(np.clip(out.round(), 0, 255).astype(np.uint8), "RGBA").save(dst, "WEBP", quality=90, alpha_quality=90, method=6)

