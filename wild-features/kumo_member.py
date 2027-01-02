"""Private #78: Kumo Tabular large (NVIDIA, weights OpenMDW 1.1 rev 42d43f7, structured-data-models 0.4.0 Apache-2.0) on the
m6r columns as a 7th member. Same commands and report as nori_member.py, with KUMO=<folder holding large/regressor.pt>.

In-context prediction only: official default size and recipe, 8 estimators as in the model card, fixed seed, prediction =
mean of the 999 quantiles. Run it without a network (unshare -rn). Prints aggregates only.
  KUMO=<dir> python wild-features/kumo_member.py check
  KUMO=<dir> python wild-features/kumo_member.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/kumo_member.py report <work_dir> <out_dir> [seeds]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nori_member as N  # noqa: E402

_M = None


def model():
    global _M
    if _M is None:
        import sdm
        import sdm.models.kumo.tabular.model as K
        K.download_checkpoint = lambda repo_id, filename, **k: os.path.join(os.environ["KUMO"], filename)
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
        p = p.mean(1)
        assert np.isfinite(p).all()
        return p
    return f


if __name__ == "__main__":
    N.NAME, N.fit = "kumo", fit
    {"report": N.report, "check": N.check}.get(sys.argv[1], N.cv)()
