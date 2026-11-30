"""P2/P3 - after every tuning change: did the top of the ranking move?

    python -m cryptonome analyze --tx T --net N --out out_before --no-timeline
    (change config / feature)
    python -m cryptonome analyze --tx T --net N --out out_after  --no-timeline
    python tools/compare_runs.py out_before out_after --top 20
"""
import argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("before"); ap.add_argument("after"); ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    b = pd.read_csv(f"{a.before}/alerts.csv").set_index("wallet"); n = pd.read_csv(f"{a.after}/alerts.csv").set_index("wallet")
    tb, ta = set(b.index[:a.top]), set(n.index[:a.top])
    print(f"Top-{a.top} overlap: {len(tb & ta)}/{a.top}  (Jaccard {len(tb & ta) / max(len(tb | ta), 1):.2f})")
    print(f"Alerts: {len(b)} -> {len(n)}")
    print("\nEntered the top list:")
    for w in sorted(ta - tb, key=lambda x: n.loc[x, "rank"]):
        print(f"  #{n.loc[w, 'rank']:<3} {w[:16]}…  {n.loc[w, 'top_signal']}")
    print("\nLeft the top list:")
    for w in sorted(tb - ta, key=lambda x: b.loc[x, "rank"]):
        new = f"now #{n.loc[w, 'rank']}" if w in n.index else "no longer an alert"
        print(f"  was #{b.loc[w, 'rank']:<3} {w[:16]}…  {new}")


if __name__ == "__main__":
    main()
