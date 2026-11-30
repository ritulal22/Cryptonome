"""Command-line interface:  python -m cryptonome <command>   (or `cryptonome <command>` once installed)

  demo       generate synthetic data, analyse, evaluate against planted truth, write reports
  generate   write a synthetic dataset (CSV, plus JSON/XML variants)
  analyze    run the pipeline on your files -> alerts.csv, report.json, report.html (+ optional model)
  evaluate   analyse and score the ranking against a ground-truth CSV (synthetic data only)
  trace      follow the money from / to a wallet
  dashboard  launch the Streamlit investigator dashboard (localhost only, offline)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import report
from .config import load_config
from .pipeline import analyze_files, evaluate


def _cfg(args):
    cfg = load_config(getattr(args, "config", None))
    if getattr(args, "geoip", None):
        cfg.geoip_db = args.geoip
    if getattr(args, "ae", None):
        cfg.ae_backend = args.ae
    return cfg


def _print_summary(res, top: int = 10):
    m = res.meta
    print(f"\nWallets scored {m['wallets_scored']}/{m['wallets_total']} · tx {m['transactions']} · IPs {m['ip_addresses']} · "
          f"graph {m['graph']['nodes']} nodes/{m['graph']['edges']} edges")
    model = m["model"]
    print(f"Scoring: {model['status']} · method: {model['method']} · "
          f"wallets {model['available_wallets']}/{model['required_wallets']} required")
    if model.get("reason"):
        print(f"  ! {model['reason']}")
    if model["status"] == "trained":
        print(f"Models: IsolationForest + AE({m['ae_backend']}) · attribution: {m['explain_method']}")
    print(f"Severity: {m['severity_counts']}")
    for r in res.reports:
        if r.dropped:
            print(f"  ! {r.kind} ingest ({Path(r.source).name}): dropped {r.dropped}")
        for w in r.warnings:
            print(f"  ! {r.kind}: {w}")
    for w in m.get("warnings", []):
        print(f"  ! {w}")
    if m.get("geoip_synthetic"):
        print("  ! GeoIP: synthetic database in use (countries/ASNs are fictional)")
    print(f"\nTop {min(top, len(res.alerts))} alerts")
    for a in res.alerts[:top]:
        why = a["reasons"][0]["text"] if a["reasons"] else "combination of weak signals"
        print(f"  #{a['rank']:<3} {a['severity']:<8} risk {a['risk']:.2f} conf {a['confidence']:.0%}  {a['wallet'][:20]}…  {why[:90]}")


def _write_outputs(res, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    report.write_csv(res, out / "alerts.csv")
    report.write_json(res, out / "report.json")
    report.write_html(res, out / "report.html")
    print(f"\nWrote {out / 'report.html'}\n      {out / 'report.json'}\n      {out / 'alerts.csv'}")


def cmd_generate(a):
    from .synth import generate, write_dataset
    paths = write_dataset(generate(a.seed, a.wallets, a.days), a.out, extra_formats=not a.no_extra)
    for k, v in paths.items():
        print(f"{k:20s} {v}")


def cmd_analyze(a):
    res = analyze_files(a.tx, a.net, _cfg(a), a.model, with_timeline=not a.no_timeline)
    if a.save_model:
        if res.ensemble is None:
            print("Model was not saved: no trained machine-learning model is available for this dataset.")
        else:
            model_path = Path(a.save_model)
            model_path.parent.mkdir(parents=True, exist_ok=True)
            res.ensemble.save(model_path)
            print(f"Model saved to {model_path}")
    _print_summary(res)
    _write_outputs(res, Path(a.out))


def cmd_evaluate(a):
    res = analyze_files(a.tx, a.net, _cfg(a), with_timeline=False)
    print(json.dumps(evaluate(res, pd.read_csv(a.truth)), indent=2))


def cmd_trace(a):
    from . import graph as cg
    res = analyze_files(a.tx, a.net, _cfg(a), with_timeline=False)
    hops = cg.trace_funds(res.graph, a.wallet, a.depth, a.direction, a.min_btc)
    if not hops:
        print("No flows found.")
    for h in hops:
        print(f"{'  ' * (h['depth'] - 1)}{h['from'][:14]}… → {h['to'][:14]}…  {h['btc']:.4f} BTC ({h['n_tx']} tx)")


def cmd_demo(a):
    from .synth import generate, write_dataset
    from .enrich import GeoIPResolver
    out = Path(a.out)
    paths = write_dataset(generate(), out / "data")
    cfg = _cfg(a)
    resolver = GeoIPResolver(cfg.geoip_db or paths["geoip"], cfg.geoip_asn_db,
                             synthetic=cfg.geoip_db is None)
    res = analyze_files([paths["transactions"]], [paths["network"]], cfg, resolver=resolver)
    _print_summary(res)
    ev = evaluate(res, pd.read_csv(paths["truth"]))
    print("\nEvaluation vs planted ground truth (synthetic):")
    print(json.dumps({k: v for k, v in ev.items() if k != "per_pattern_best_rank"}, indent=2))
    for p, r in ev["per_pattern_best_rank"].items():
        print(f"  {p:<11} wallets={r['n']:<3} best rank={r['best_rank']}  median rank={r['median_rank']}")
    _write_outputs(res, out)


def cmd_dashboard(a):
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("Streamlit is not installed.  pip install streamlit   (or open the offline HTML report:\n"
              "  python -m cryptonome analyze --tx ... --net ... --out out)")
        return 1
    app = Path(__file__).parent / "dashboard" / "app.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
    if a.tx:
        env["CRYPTONOME_TX"] = os.pathsep.join(a.tx)
    if a.net:
        env["CRYPTONOME_NET"] = os.pathsep.join(a.net)
    if a.config:
        env["CRYPTONOME_CONFIG"] = a.config
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.address", "127.0.0.1", "--server.port", str(a.port),
           "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    return subprocess.call(cmd, env=env)


def build_parser():
    p = argparse.ArgumentParser(prog="cryptonome", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s, need_data=True):
        s.add_argument("--tx", nargs="+", required=need_data, help="transaction file(s): CSV/JSON/JSONL/XML")
        s.add_argument("--net", nargs="+", help="network observation file(s)")
        s.add_argument("--config", help="YAML config overriding defaults")
        s.add_argument("--geoip", help="GeoIP database: CSV (network,country,asn,org) or .mmdb")
        s.add_argument("--ae", choices=["sklearn", "torch", "none"], help="autoencoder backend")

    s = sub.add_parser("demo", help="end-to-end demo on synthetic data")
    s.add_argument("--out", default="out"); s.add_argument("--config"); s.add_argument("--geoip"); s.add_argument("--ae", choices=["sklearn", "torch", "none"])
    s.set_defaults(fn=cmd_demo)

    s = sub.add_parser("generate", help="write a synthetic dataset")
    s.add_argument("--out", default="data"); s.add_argument("--seed", type=int, default=7)
    s.add_argument("--wallets", type=int, default=300); s.add_argument("--days", type=int, default=30)
    s.add_argument("--no-extra", action="store_true", help="skip the JSON/XML variants")
    s.set_defaults(fn=cmd_generate)

    s = sub.add_parser("analyze", help="analyse your data")
    common(s)
    s.add_argument("--out", default="out"); s.add_argument("--model", help="reuse a saved model (only load files you created)")
    s.add_argument("--save-model"); s.add_argument("--no-timeline", action="store_true")
    s.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("evaluate", help="score ranking against ground truth CSV")
    common(s); s.add_argument("--truth", required=True)
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("trace", help="follow the money")
    common(s); s.add_argument("--wallet", required=True)
    s.add_argument("--depth", type=int, default=3); s.add_argument("--direction", choices=["out", "in"], default="out")
    s.add_argument("--min-btc", type=float, default=0.0)
    s.set_defaults(fn=cmd_trace)

    s = sub.add_parser("dashboard", help="launch Streamlit dashboard")
    common(s, need_data=False); s.add_argument("--port", type=int, default=8501)
    s.set_defaults(fn=cmd_dashboard)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
