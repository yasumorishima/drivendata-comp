"""Submit one member of the candidate pool (pool.py, pool_pick.py): columns and learners named by "variant" in
requests/submit.json, e.g. "v8:icl+gp" = the v8 columns (v5 + said_ktea3), average of TabICL v2 and a Gaussian process.

Column sets: v5, v8, m5 = v5 + the answer misfit column of misfit.py,
m6 = the same column shrunk (#39), s6 = m6 with one model per instrument (#46), v4a = v5 with the raw item answers in place of the item Ridge column (pool_ans.py) (v3 without audio is not offered). Learners: ridge, tabpfn (Built with PriorLabs-TabPFN), icl, dpt, gp,
mlp = RealMLP trained from scratch, five random states averaged (mlp_member.py, #57 and #58), mitra = Mitra v2 (#50), ebm = additive model with known directions (#63).
m6r = m6 with the training side of the item Ridge column averaged over ten inner splits (#71); v5r, s6r the same.
Chosen by CV on the training students only. Each test student is predicted from their own row and the training rows only.
"A / B / C" is the equal average of several members; v21 (#44) = v5 with four learners / v4a:ridge+tabpfn+icl / m6 with four;
v22 (#46) = v21 / s6 with four; v25 (#58) = v22 / m6:mlp;
v26 (#61) = v25 / s6:mlp1 (mlp1 = one random state, the form that was measured).
  [VARIANT=v8:gp] python wild-features/variant.py submit <data_dir> <out.csv>
Prints aggregates only.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_item as I  # noqa: E402
import v4  # noqa: E402
import v6  # noqa: E402
import v7  # noqa: E402

V4 = v4.table


def one(name, out):
    cols, use = name.split(":")
    use = tuple(use.split("+"))
    I.INNER = 10 if cols in ("v5r", "m6r", "s6r") else 1  # r: item Ridge column averaged over ten inner splits (#71)
    cols = cols.removesuffix("r")
    assert cols in ("v5", "v8", "m5", "m6", "s6", "v4a") and use and set(use) <= {"ridge", "tabpfn", "icl", "dpt", "gp", "mlp", "mlp1", "mitra", "ebm"} and len(set(use)) == len(use)
    v4.table = V4
    if cols == "v8":
        v4.table = v6.table
    if cols in ("m5", "m6", "s6"):
        import misfit
        v4.table = misfit.table if cols == "m5" else misfit.table_shrunk
    print("variant", name, flush=True)
    sys.argv[3] = out
    v7.main(use=use, answers=cols == "v4a", split=cols == "s6")


if __name__ == "__main__":
    name = os.environ.get("VARIANT") or json.load(open(os.path.join(HERE, "..", "requests", "submit.json")))["variant"]
    names, out = name.split(" / "), sys.argv[3]
    if len(names) == 1:
        one(name, out)
    else:
        q = []
        for i, n in enumerate(names):
            one(n, f"{out}.part{i}")
            q.append(pd.read_csv(f"{out}.part{i}").set_index("subject_id").outcome_score)
            os.remove(f"{out}.part{i}")
        assert all(x.index.equals(q[0].index) for x in q)
        q = pd.concat(q, axis=1, keys=names)
        q.mean(axis=1).rename("outcome_score").reset_index().to_csv(out, index=False)
        print(f"wrote {len(q)} rows, equal average of {len(names)}; sd {q.mean(axis=1).std():.2f}")
        print(q.corr().round(3).to_string())
