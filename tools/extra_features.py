"""P2 - example of adding a NEW signal. Peel-chain ratio: share of a wallet's multi-output sends where one
output takes >= `big` of the value (small payment + large change forwarded onward).

Wire-in (3 steps):
  1. src/cryptonome/schema.py : add  FeatureSpec("peel_ratio", "behavioral", "Peel-chain pattern",
        "{v} of its multi-output sends keep >=80% on one output (typical: {m}) - peel-chain / layering", False, "{:.0%}")
  2. src/cryptonome/features.py : before `F = F.fillna(0.0)` at the end add
        from tools.extra_features import peel_ratio   # or paste the function into features.py
        F["peel_ratio"] = peel_ratio(edges)
  3. make test   (the planted-pattern tests must stay green), then compare_runs.py before/after.
"""
import pandas as pd


def peel_ratio(edges: pd.DataFrame, big: float = 0.8) -> pd.Series:
    g = edges.groupby(["src", "txid"]).agg(n=("dst", "nunique"), tot=("amount_btc", "sum"), mx=("amount_btc", "max")).reset_index()
    g = g[g["n"] >= 2]
    if g.empty:
        return pd.Series(dtype=float)
    g["peel"] = (g["mx"] / g["tot"]) >= big
    return g.groupby("src")["peel"].mean().rename("peel_ratio")


if __name__ == "__main__":     # self-test
    e = pd.DataFrame({"txid": ["a", "a", "b", "b", "c"], "src": ["W"] * 5, "dst": ["P1", "C1", "P2", "C2", "X"],
                      "amount_btc": [0.1, 0.9, 0.5, 0.5, 1.0]})
    r = peel_ratio(e)
    assert abs(r["W"] - 0.5) < 1e-9, r        # tx a is a peel (90% on one output), b is not, c has one output -> ignored
    print("peel_ratio self-test OK:", r.to_dict())
