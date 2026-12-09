"""Frozen RETFound [CLS||mean-patch] features for public glaucoma/normal images (RIM-ONE DL, HYGD)."""
import os, sys, glob, json, re, csv, time
sys.path.insert(0, "/tmp/scratchpad/probe")
import extract as X                     # sets MPS fallback, imports training as T
import numpy as np
from PIL import Image
T = X.T
PUB = "/Users/oscarchung/Documents/Python Projects/Fundus-To-VF-Generation/data/external/public_glaucoma"
OUT = "/tmp/scratchpad/gate"
rows = []
for p in sorted(glob.glob(f"{PUB}/rimone/RIM-ONE_DL_images/partitioned_randomly/*/*/*.png")):
    lab = 1 if "/glaucoma/" in p else 0
    name = os.path.basename(p)
    grp = re.match(r"(r3_[A-Za-z]+-\d+)", name).group(1) if name.startswith("r3_") else name.split(".")[0]
    rows.append(dict(path=p, label=lab, source="rimone", group="rimone_" + grp))
hy = glob.glob(f"{PUB}/hygd/hill*/")[0]
for r in csv.DictReader(open(hy + "Labels.csv")):
    rows.append(dict(path=hy + "Images/" + r["Image Name"], label=int(r["Label"] == "GON+"),
                     source="hygd", group="hygd_" + r["Patient"]))
assert all(os.path.exists(r["path"]) for r in rows)
print({s: (sum(r["source"] == s and r["label"] == 1 for r in rows), sum(r["source"] == s and r["label"] == 0 for r in rows))
       for s in ("rimone", "hygd")}, flush=True)
enc = T.base_model.to(T.DEVICE).eval()
t0 = time.time()
F = X.run(lambda x: X.encode_plain(enc, x), lambda j: T.val_transform(Image.open(rows[j]["path"]).convert("RGB")), len(rows))
np.save(f"{OUT}/public_feats.npy", F); json.dump(rows, open(f"{OUT}/public_rows.json", "w"))
print("done", F.shape, f"{time.time()-t0:.0f}s")
