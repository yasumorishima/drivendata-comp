"""Private #83: TabSil 1.5 (aiden-jeon/tabsil-1-5 rev 72c382f, Apache-2.0, tabsil 0.2.6) on the m6r columns, added to #79.

In-context prediction only, default settings (8 members, fixed seed), TABSIL=<folder holding config.json and model.safetensors>.
Run it without a network (unshare -rn). Prints aggregates only.
  TABSIL=<dir> python wild-features/tabsil_member.py check
  TABSIL=<dir> python wild-features/tabsil_member.py <data_dir> <forced_dir> <seed> <out_dir>
  NEW=tabsil python wild-features/kumo_member.py split <work_dir> [seeds]       # report against the #79 reference
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nori_member as N  # noqa: E402

_M = None


def fit(xa, ya):
    global _M
    from tabsil import TabSilRegressor
    if _M is None:
        from tabsil.hub import from_pretrained
        _M = from_pretrained(os.environ["TABSIL"])
    m = TabSilRegressor(*_M, device="cpu", random_state=0)
    m.fit(np.asarray(xa, np.float64), np.asarray(ya, np.float64))

    def f(x):
        p = np.asarray(m.predict(np.asarray(x, np.float64))).ravel()
        assert np.isfinite(p).all() and len(p) == len(x)
        return p
    return f


if __name__ == "__main__":
    N.NAME, N.fit = "tabsil", fit
    N.check() if sys.argv[1] == "check" else N.cv()
