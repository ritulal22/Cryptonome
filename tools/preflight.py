"""P4 - run at Hour 6, 20 and 28 on the PRESENTATION laptop:   PYTHONPATH=src python tools/preflight.py [--tx T --net N]
Checks everything that has failed demos before. Exit code 1 if a blocking check fails."""
import argparse, importlib, socket, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ok_all = True


def check(name, ok, detail="", blocking=True):
    global ok_all
    print(f"[{'PASS' if ok else ('FAIL' if blocking else 'WARN')}] {name}" + (f" - {detail}" if detail else ""))
    if not ok and blocking:
        ok_all = False


def has(m):
    try:
        importlib.import_module(m); return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tx", nargs="+"); ap.add_argument("--net", nargs="+"); a = ap.parse_args()
    check("Python >= 3.10", sys.version_info >= (3, 10), sys.version.split()[0])
    for m in ("numpy", "pandas", "networkx", "sklearn", "scipy", "yaml", "joblib"):
        check(f"core import: {m}", has(m))
    check("streamlit installed (dashboard)", has("streamlit"), "else use the HTML report", blocking=False)
    check("shap installed", has("shap"), "optional - built-in Shapley is used otherwise", blocking=False)
    d3 = ROOT / "src/cryptonome/dashboard/static/vendor/d3.min.js"
    check("D3 vendored for offline zoom", d3.exists(), "run: make vendor-d3 while online", blocking=False)
    check("fallback report exists", (ROOT / "data/sample_report.html").exists(), "data/sample_report.html")
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=1.5).close(); online = True
    except OSError:
        online = False
    print(f"[INFO] internet reachable: {online}  (the system needs none; test once with Wi-Fi OFF)")

    from cryptonome.config import Config
    from cryptonome.enrich import GeoIPResolver
    from cryptonome.pipeline import analyze_files
    from cryptonome import report
    geo = GeoIPResolver()
    has_real_geoip = geo.source != "none" and not geo.synthetic
    check("real GeoIP database configured", has_real_geoip,
          "configure a real offline database; GeoIP stays unknown otherwise", blocking=False)
    tx, net = a.tx, a.net
    if not tx:
        from cryptonome.synth import generate, write_dataset
        d = Path(tempfile.mkdtemp()); p = write_dataset(generate(), d, extra_formats=False); tx, net = [p["transactions"]], [p["network"]]
    t = time.time()
    try:
        res = analyze_files(tx, net, Config())
        check("pipeline runs", True, f"{time.time() - t:.1f}s, {res.meta['alerts']} alerts, {res.meta['wallets_scored']} wallets")
        check("at least one alert", res.meta["alerts"] > 0, "else lower severity_thresholds", blocking=False)
        out = Path(tempfile.mkdtemp()) / "r.html"; report.write_html(res, out)
        check("HTML report written", out.stat().st_size > 50_000, f"{out.stat().st_size // 1024} KB")
    except Exception as e:
        check("pipeline runs", False, f"{type(e).__name__}: {e}")
    print("\nREADY" if ok_all else "\nNOT READY - fix the FAIL lines above")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
