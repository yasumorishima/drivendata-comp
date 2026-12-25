"""Submit one member of the candidate pool (pool.py, pool_pick.py): columns and learners named by "variant" in
requests/submit.json, e.g. "v8:icl+gp" = the v8 columns (v5 + said_ktea3), average of TabICL v2 and a Gaussian process.

Column sets: v5, v8, m5 = v5 + the answer misfit column of misfit.py,
m6 = the same column shrunk (#39), v4a = v5 with the raw item answers in place of the item Ridge column (pool_ans.py) (v3 without audio is not offered). Learners: ridge, tabpfn (Built with PriorLabs-TabPFN), icl, dpt, gp.
Chosen by CV on the training students only. Each test student is predicted from their own row and the training rows only.
  [VARIANT=v8:gp] python wild-features/variant.py submit <data_dir> <out.csv>
Prints aggregates only.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v4  # noqa: E402
import v6  # noqa: E402
import v7  # noqa: E402

if __name__ == "__main__":
    name = os.environ.get("VARIANT") or json.load(open(os.path.join(HERE, "..", "requests", "submit.json")))["variant"]
    cols, use = name.split(":")
    use = tuple(use.split("+"))
    assert cols in ("v5", "v8", "m5", "m6", "v4a") and use and set(use) <= {"ridge", "tabpfn", "icl", "dpt", "gp"} and len(set(use)) == len(use)
    if cols == "v8":
        v4.table = v6.table
    if cols in ("m5", "m6"):
        import misfit
        v4.table = misfit.table if cols == "m5" else misfit.table_shrunk
    print("variant", name, flush=True)
    v7.main(use=use, answers=cols == "v4a")
