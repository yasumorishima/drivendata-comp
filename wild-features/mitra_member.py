"""Private #50: Mitra v2 (Apache-2.0, autogluon/mitra-regressor-2) on the m6 columns as a 5th member of v22.

In-context prediction only, no fine-tuning. Follows the official code: gaps filled with the training mean, constant columns dropped, outcome scaled to 0..1 by
the training min and max, 1000 bins over -0.5..1.5, prediction = mean of the bin centres. The official random sign flips
(features, outcome) are drawn 4 times with a fixed seed and averaged. The model code comes from the autogluon.tabular
wheel (1.6.4), loaded from a folder without importing AutoGluon itself.

  python wild-features/mitra_member.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/mitra_member.py report <shrunk_dir> <ans_fold_dir> <separate_dir> <out_dir> [seeds]
  python wild-features/mitra_member.py check      (synthetic data: speed, one-by-one = all at once)
Optional: MITRA_SRC (folder holding autogluon/tabular/models/mitra) and MITRA_W (folder with config.json, model.safetensors);
without them both are downloaded, versions pinned.
"""
import os
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_M = None
WHL = "f3fc6e4ee0baf16c1d7558b4c386ba540fb77669e0f9a3dedf58d213962b7746"
REV = "246c7d310fff04296a2388df5f448e3ffe809283"  # of autogluon/mitra-regressor-2


def fetch():
    """Model code and weights into a temporary folder, versions pinned (only public files come down, nothing goes up)."""
    import glob
    import hashlib
    import subprocess
    import tempfile
    import zipfile
    from huggingface_hub import snapshot_download
    d = tempfile.mkdtemp()
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "-d", d, "autogluon.tabular==1.6.4"], check=True)
    w = glob.glob(d + "/*.whl")[0]
    assert hashlib.sha256(open(w, "rb").read()).hexdigest() == WHL
    with zipfile.ZipFile(w) as z:
        z.extractall(d + "/src", [n for n in z.namelist() if "/models/mitra/" in n])
    return d + "/src", snapshot_download("autogluon/mitra-regressor-2", revision=REV, local_dir=d + "/w")


def model():
    global _M
    if _M is None:
        src, w = (os.environ["MITRA_SRC"], os.environ["MITRA_W"]) if "MITRA_SRC" in os.environ else fetch()
        p = ""
        for k in ("autogluon", "tabular", "models", "mitra", "_internal"):  # empty parents: AutoGluon is not imported
            p = f"{p}.{k}" if p else k
            m = types.ModuleType(p)
            m.__path__ = [os.path.join(src, *p.split("."))]
            sys.modules[p] = m
        from autogluon.tabular.models.mitra._internal.models.tab2d import Tab2D
        _M = Tab2D.from_pretrained(w, device="cpu").eval()
    return _M


def predict(xa, ya, xb, draws=4):
    import torch
    m = model()
    xa, xb, ya = (np.asarray(v, np.float32) for v in (xa, xb, ya))
    fill = np.nanmean(xa, axis=0)  # official: gaps get the training mean, before constant columns are looked for
    xa, xb = np.where(np.isnan(xa), fill, xa), np.where(np.isnan(xb), fill, xb)
    k = xa.std(axis=0) > 0
    xa, xb = xa[:, k], xb[:, k]
    assert (~k).sum() <= 1, f"{(~k).sum()} columns dropped"  # a silent loss of 14 columns happened once
    assert np.isfinite(xa).all() and np.isfinite(xb).all()
    lo, hi = ya.min(), ya.max()
    z = (ya - lo) / (hi - lo)
    bins = torch.linspace(-0.5, 1.5, 1001)
    mid = bins[:-1] + (bins[1] - bins[0]) / 2
    rng, out = np.random.default_rng(0), []
    no = lambda *s: torch.zeros(s, dtype=torch.bool)  # noqa: E731
    for d in range(draws):
        sg = rng.choice([-1, 1], size=xa.shape[1]).astype(np.float32)
        flip = d % 2 == 1
        t = torch.tensor(1 - z if flip else z)
        y = (torch.bucketize(t, bins) - 1).clamp(0, 999).long()
        with torch.no_grad():
            q = m(torch.tensor(xa * sg)[None], y[None], torch.tensor(xb * sg)[None], no(1, xa.shape[1]), no(1, len(xa)), no(1, len(xb)))
        v = (torch.softmax(q[0].float(), -1) * mid).sum(-1).numpy()
        out.append(1 - v if flip else v)
    return np.mean(out, axis=0) * (hi - lo) + lo


def fit(xa, ya):
    return lambda x: predict(xa, ya, x)


def check():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(541, 20))
    y = x[:, 0] * 2 + x[:, 1] * x[:, 2] + rng.normal(size=541)
    t = time.time()
    p = predict(x[:432], y[:432], x[432:])
    print(f"{time.time() - t:.0f} s for 109 rows; r {np.corrcoef(p, y[432:])[0, 1]:.3f}")
    one = np.concatenate([predict(x[:432], y[:432], x[i:i + 1]) for i in (432, 480, 540)])
    print("max difference one by one:", np.abs(one - p[[0, 48, 108]]).max())


def main():
    import pandas as pd
    from sklearn.model_selection import KFold
    import compare_item as I
    import misfit as M
    import pool
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    c = pd.read_csv(d + "train_clip_metadata.csv")
    c = c[c.item_score.notna() & (c.task == "blending")]
    P = c.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index)
    o = pd.DataFrame({"fold": 0, "y": y, "mitra": 0.0}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        ca, cb = I.item_cols("item1", X, y, ia, ib)
        z = M.shrunk(P, ia, f.ktea3)[0]
        o.loc[ib, "fold"] = i
        o.loc[ib, "mitra"] = predict(f.loc[ia].join(ca).join(z), y[ia], f.loc[ib].join(cb).join(z))
        print(f"seed {s} fold {i}", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


def report():
    import pandas as pd
    import misfit as M
    r = {}
    for s in [int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "6,7,8").split(",")]:
        o, n, e, h = (pd.read_parquet(f"{sys.argv[k]}/{s}.parquet") for k in (2, 3, 4, 5))
        o.index = n.index
        e, h = e.reindex(n.index), h.reindex(n.index)
        for w in (n, e, h):
            assert (o.fold == w.fold).all() and (o.y == w.y).all()
        v7, m6 = (o[[f"{c}:{m}" for m in M.L]].mean(axis=1) for c in ("v5", "shr"))
        v22 = (v7 + n[["ridge", "tabpfn", "icl"]].mean(axis=1) + m6 + e[M.L].mean(axis=1)) / 4
        q = h.mitra
        print(f"seed {s} corr of mitra with v22 {np.corrcoef(q, v22)[0, 1]:.4f}, v7 {np.corrcoef(q, v7)[0, 1]:.4f}")
        for name, old, new in (("v22+mitra - v22", v22, (4 * v22 + q) / 5), ("mitra - v22", v22, q), ("mitra - v7", v7, q)):
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - p)[k] ** 2).sum() / v for p in (old, new)])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    {"report": report, "check": check}.get(sys.argv[1], main)()
