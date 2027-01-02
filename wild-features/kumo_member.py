"""Private #78: Kumo Tabular large (NVIDIA, weights OpenMDW 1.1 rev 42d43f7, structured-data-models 0.4.0 Apache-2.0) on the
m6r columns as a 7th member. Same commands and report as nori_member.py, with KUMO=<folder holding large/regressor.pt>.

In-context prediction only: official default size and recipe, 8 estimators as in the model card, fixed seed, prediction =
mean of the 999 quantiles. Run it without a network (unshare -rn). Prints aggregates only.
  KUMO=<dir> python wild-features/kumo_member.py check
  KUMO=<dir> python wild-features/kumo_member.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/kumo_member.py report <work_dir> <out_dir> [seeds]
  python wild-features/kumo_member.py ktea3 <work_dir> [seeds]     # #79: added for the ktea3 students only
  python wild-features/kumo_member.py nested <work_dir> [seeds]    # #79: none / nori / kumo chosen per instrument on half of the students
  python wild-features/kumo_member.py split <work_dir> [seeds]     # #80: SPLIT=1 predictions (<work_dir>/kumosep) added to #79; NEW=kumoans for #82
  python wild-features/kumo_member.py both <work_dir> [seeds] / both-nested <work_dir>   # #81: Nori and s6r:kumo too, ktea3 only
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nori_member as N  # noqa: E402

_M, DIST = None, None
REV = "42d43f72723557a6efef7c52318a3833a8c99452"  # of nvidia/Kumo-Tabular


def model():
    global _M
    if _M is None:
        import sdm
        import sdm.models.kumo.tabular.model as K
        def local(repo_id, filename, **k):  # weights pinned; only public files come down, nothing goes up
            if "KUMO" in os.environ:
                return os.path.join(os.environ["KUMO"], filename)
            from huggingface_hub import hf_hub_download
            return hf_hub_download(repo_id, filename, revision=REV)
        K.download_checkpoint = local
        _M = sdm.models.KumoTabular(task="regression", device="cpu")
    return _M


def fit(xa, ya):
    import sdm
    import torch
    m, c = model(), [f"c{i}" for i in range(np.shape(xa)[1])]

    def table(v, k):
        return sdm.TableTensor.from_pandas(pd.DataFrame(np.asarray(v, np.float32), columns=k), {n: "numerical" for n in k}, device="cpu")
    a, y = table(xa, c), table(np.asarray(ya, np.float32).reshape(-1, 1), ["y"])

    def f(x):
        with torch.no_grad():
            o = m(x_context=a, y_context=y, x_query=table(x, c), num_estimators=8, generator=torch.Generator().manual_seed(0))
        p = o.numerical.double().numpy()
        assert p.shape == (len(x), 999), p.shape
        if DIST is not None and len(x) > 1:  # #84: spread and skew of the predicted distribution, one table per call
            DIST.append(np.c_[p.std(1), p.mean(1) - np.median(p, 1)])
        p = p.mean(1)
        assert np.isfinite(p).all()
        return p
    return f


def arms(w, s, names):
    """Outcome, ktea3, fold, reference (v26 with m6r) and the reference with each learner as a 7th member."""
    import misfit as M
    import twin_member as W
    o, _, v26 = W.v26(w, s)

    def read(k):
        t = pd.read_parquet(f"{w}/{k}/{s}.parquet").reindex(o.index)
        assert (t.fold == o.fold).all() and (t.y == o.y).all()
        return t
    ref = v26 + (read("inner").thin - o[[f"shr:{m}" for m in M.L]].mean(axis=1)) / 6
    return o.y.to_numpy(), (o.ktea3 == 1).to_numpy(), o.fold.to_numpy(), ref.to_numpy(), [((6 * ref + read(k)[k]) / 7).to_numpy() for k in names]


def seeds(default):
    return [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else default).split(",")]


def ktea3():
    import misfit as M
    r, E = {}, []
    for s in seeds("15,16,17"):
        y, k3, fold, ref, (p,) = arms(sys.argv[2], s, ["kumo"])
        q = np.where(k3, p, ref)
        E.append((y - ref) ** 2 - (y - q) ** 2)
        for g, k in (("all", y == y), ("ktea3", k3), ("wj4", ~k3)):
            for i in range(5):
                j = k & (fold == i)
                v = ((y[j] - y[j].mean()) ** 2).sum()
                r.setdefault(g, []).append([1 - ((y - z)[j] ** 2).sum() / v for z in (ref, q)])
    with np.errstate(all="ignore"):
        M.show(r, "ktea3 only - ref")
    B = np.random.default_rng(0).integers(0, len(y), (4000, len(y)))
    z = np.mean(E, 0)[B].sum(1) / ((y[B] - y[B].mean(1, keepdims=True)) ** 2).sum(1)
    print(f"students resampled 90% [{np.quantile(z, .05):+.5f}, {np.quantile(z, .95):+.5f}]")


def split():
    import misfit as M
    r, E = {}, {}
    for s in seeds("12,13,14"):
        y, k3, fold, ref, (p,) = arms(sys.argv[2], s, ["kumo"])
        t = pd.read_parquet(f"{sys.argv[2]}/{os.environ.get("NEW", "kumosep")}/{s}.parquet")
        assert (t.y.to_numpy() == y).all() and (t.fold.to_numpy() == fold).all()
        t, base, n = t.drop(columns=["y", "fold"]).iloc[:, 0].to_numpy(), np.where(k3, p, ref), np.where(k3, 7, 6)
        new = (n * base + t) / (n + 1)
        print(f"seed {s} corr with the reference {np.corrcoef(t, base)[0, 1]:.4f}, kumo {np.corrcoef(t, 7 * p - 6 * ref)[0, 1]:.4f}")
        for c, (u, v) in {"added - ref": (base, new), "new - m6r:kumo": (7 * p - 6 * ref, t)}.items():
            E.setdefault(c, []).append((y - u) ** 2 - (y - v) ** 2)
            for g, k in (("all", y == y), ("ktea3", k3), ("wj4", ~k3)):
                for i in range(5):
                    j = k & (fold == i)
                    w = ((y[j] - y[j].mean()) ** 2).sum()
                    r.setdefault(c, {}).setdefault(g, []).append([1 - ((y - z)[j] ** 2).sum() / w for z in (u, v)])
    B = np.random.default_rng(0).integers(0, len(y), (4000, len(y)))
    for c in r:
        M.show(r[c], c)
        z = np.mean(E[c], 0)[B].sum(1) / ((y[B] - y[B].mean(1, keepdims=True)) ** 2).sum(1)
        print(f"{c} students resampled 90% [{np.quantile(z, .05):+.5f}, {np.quantile(z, .95):+.5f}]")


def nine(s):
    """Outcome, ktea3, fold, the #79 reference, and it with Nori / s6r:kumo / both added for the ktea3 students."""
    y, k3, fold, ref, (k, n) = arms(sys.argv[2], s, ["kumo", "nori"])
    t = pd.read_parquet(f"{sys.argv[2]}/kumosep/{s}.parquet")
    assert (t.y.to_numpy() == y).all() and (t.fold.to_numpy() == fold).all()
    n, t = 7 * n - 6 * ref, t.kumo.to_numpy()
    return y, k3, fold, [np.where(k3, v, ref) for v in (k, (7 * k + n) / 8, (7 * k + t) / 8, (7 * k + n + t) / 9)]


def both():
    import misfit as M
    r, E = {}, {}
    for s in seeds("15,16,17"):
        y, k3, fold, P = nine(s)
        for c, q in zip(("nori", "s6r:kumo", "both (main)"), P[1:]):
            E.setdefault(c, []).append((y - P[0]) ** 2 - (y - q) ** 2)
            for g, k in (("all", y == y), ("ktea3", k3)):
                for i in range(5):
                    j = k & (fold == i)
                    v = ((y[j] - y[j].mean()) ** 2).sum()
                    r.setdefault(c, {}).setdefault(g, []).append([1 - ((y - z)[j] ** 2).sum() / v for z in (P[0], q)])
    B = np.random.default_rng(0).integers(0, len(y), (4000, len(y)))
    for c in r:
        M.show(r[c], c)
        z = np.mean(E[c], 0)[B].sum(1) / ((y[B] - y[B].mean(1, keepdims=True)) ** 2).sum(1)
        print(f"{c} students resampled 90% [{np.quantile(z, .05):+.5f}, {np.quantile(z, .95):+.5f}]")


def both_nested():
    from collections import Counter
    D = [nine(s) for s in seeds("12,13,14,18,19,20")]
    y, k3 = D[0][:2]
    L = np.mean([[(y - z) ** 2 for z in d[3]] for d in D], axis=0)
    rng, out, pick = np.random.default_rng(0), [], Counter()
    for _ in range(100):
        h = np.zeros(len(y), bool)
        h[rng.permutation(len(y))[:len(y) // 2]] = True
        c = int(L[:, h & k3].mean(1).argmin())
        out.append([(L[0] - L[c])[j].sum() / ((y[j] - y[j].mean()) ** 2).sum() for j in (h, ~h)])
        pick[("none", "nori", "s6r:kumo", "both")[c]] += 1
    a, b = np.array(out).T
    print(f"gain on the choosing half {a.mean():+.4f}, on the other half {b.mean():+.4f} (sd {b.std():.4f}), positive {(b > 0).sum()}/100; picked {dict(pick)}")


def nested():
    from collections import Counter
    D = [arms(sys.argv[2], s, ["nori", "kumo"]) for s in seeds("12,13,14,18,19,20")]
    y, k3 = D[0][:2]
    L = np.mean([[(y - z) ** 2 for z in (d[3], *d[4])] for d in D], axis=0)  # choice x student
    rng, out, pick = np.random.default_rng(0), [], Counter()
    for _ in range(100):
        h = np.zeros(len(y), bool)
        h[rng.permutation(len(y))[:len(y) // 2]] = True
        c = {g: int(L[:, h & (k3 == g)].mean(1).argmin()) for g in (True, False)}
        new = np.where(k3, L[c[True]], L[c[False]])
        out.append([(L[0] - new)[j].sum() / ((y[j] - y[j].mean()) ** 2).sum() for j in (h, ~h)])
        pick[tuple(("none", "nori", "kumo")[c[g]] for g in (True, False))] += 1
    a, b = np.array(out).T
    print(f"gain on the choosing half {a.mean():+.4f}, on the other half {b.mean():+.4f} (sd {b.std():.4f}), positive {(b > 0).sum()}/100")
    print("picked (ktea3, wj4):", dict(pick))


if __name__ == "__main__":
    N.NAME, N.fit = "kumo", fit
    {"report": N.report, "check": N.check, "ktea3": ktea3, "nested": nested, "split": split, "both": both, "both-nested": both_nested}.get(sys.argv[1], N.cv)()
