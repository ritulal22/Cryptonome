"""P3 - Hour 10-14.  Manual review loop for the top alerts on REAL data.

Step 1 - export a sheet to fill in (verdict column: y = plausible lead, n = false positive, ? = unsure):
    PYTHONPATH=src python tools/review_alerts.py export --tx T.csv --net N.csv --top 30 --out review.csv
Step 2 - after filling the verdict column, score it:
    PYTHONPATH=src python tools/review_alerts.py score review.csv
"""
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cryptonome.config import load_config
from cryptonome.pipeline import analyze_files


def export(a):
    cfg = load_config(a.config)
    res = analyze_files(a.tx, a.net, cfg, with_timeline=False)
    rows = [{"rank": x["rank"], "wallet": x["wallet"], "severity": x["severity"], "risk": x["risk"],
             "reason_1": x["reasons"][0]["text"] if x["reasons"] else "", "reason_2": x["reasons"][1]["text"] if len(x["reasons"]) > 1 else "",
             "n_tx": x["n_tx"], "verdict": ""} for x in res.alerts[:a.top]]
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"Wrote {a.out} ({len(rows)} alerts). Fill the 'verdict' column with y / n / ?")


def score(a):
    d = pd.read_csv(a.sheet).fillna({"verdict": ""})
    d = d[d["verdict"].astype(str).str.lower().isin(["y", "n"])]
    if d.empty:
        print("No y/n verdicts found."); return 1
    d["ok"] = d["verdict"].str.lower().eq("y")
    print(f"Reviewed {len(d)} alerts -> precision {d['ok'].mean():.0%}")
    for k in (10, 20, 30):
        sub = d[d["rank"] <= k]
        if len(sub):
            print(f"  precision in top {k:<3}: {sub['ok'].mean():.0%} ({int(sub['ok'].sum())}/{len(sub)})")
    bad = d[~d["ok"]]
    if len(bad):
        print("\nFalse positives - look for a shared cause (hubs? one feature?):")
        for r in bad.itertuples():
            print(f"  #{r.rank} {str(r.wallet)[:16]}…  {r.reason_1}")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("--tx", nargs="+", required=True); e.add_argument("--net", nargs="+")
    e.add_argument("--config"); e.add_argument("--top", type=int, default=30); e.add_argument("--out", default="review.csv"); e.set_defaults(fn=export)
    s = sub.add_parser("score"); s.add_argument("sheet"); s.set_defaults(fn=score)
    a = ap.parse_args(); return a.fn(a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
