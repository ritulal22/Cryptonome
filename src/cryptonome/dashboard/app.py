"""Cryptonome investigator dashboard (Streamlit). Launch with:  cryptonome dashboard --tx ... --net ...

Fully offline: binds to localhost only, usage-statistics disabled by the launcher, no external assets.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from cryptonome import report
from cryptonome.config import Config, load_config
from cryptonome.enrich import GeoIPResolver
from cryptonome.pipeline import SEVERITIES, analyze_files, explain_wallet

ALLOWED = {".csv", ".json", ".jsonl", ".xml", ".tsv"}
SOURCES = ["Local paths", "Upload files", "Synthetic demo"]

DASHBOARD_CSS = """
<style>
.stApp {
  background:
    radial-gradient(ellipse at 12% 0%, rgba(80, 130, 255, .08), transparent 34rem),
    #f4f7fb;
  color: #17243b;
}
[data-testid="stAppViewContainer"] { background: transparent; }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1480px; padding-top: 1.8rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #f8faff 0%, #eef3fb 100%);
  border-right: 1px solid #e3eaf4;
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 {
  color: #152541;
  letter-spacing: -.03em;
}
[data-testid="stMetric"] {
  min-height: 116px;
  padding: 18px 20px;
  border: 1px solid #e3eaf4;
  border-radius: 18px;
  background: rgba(255, 255, 255, .88);
  box-shadow: 0 8px 24px rgba(27, 45, 80, .045);
}
[data-testid="stMetricLabel"] { color: #6a7890; font-size: .82rem; font-weight: 650; }
[data-testid="stMetricValue"] { color: #17243b; font-size: 1.75rem; font-weight: 750; }
[data-testid="stMetricDelta"] { font-size: .76rem; }
.stTabs [data-baseweb="tab-list"] {
  gap: 8px;
  padding: 5px;
  border: 1px solid #e3eaf4;
  border-radius: 15px;
  background: rgba(255, 255, 255, .72);
}
.stTabs [data-baseweb="tab"] {
  height: 42px;
  padding: 0 17px;
  border-radius: 11px;
  color: #60708a;
  font-weight: 650;
}
.stTabs [aria-selected="true"] {
  background: #e8efff;
  color: #244eb5;
}
.stTabs [data-baseweb="tab-highlight"] { background: transparent; }
.stButton > button, .stDownloadButton > button {
  min-height: 42px;
  border: 0;
  border-radius: 12px;
  background: linear-gradient(135deg, #315bd5, #5749c7);
  color: #fff;
  font-weight: 650;
  box-shadow: 0 5px 14px rgba(49, 91, 213, .19);
  transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border: 0;
  color: #fff;
  transform: translateY(-1px);
  box-shadow: 0 8px 18px rgba(49, 91, 213, .25);
}
[data-testid="stDataFrame"], [data-testid="stAlert"] {
  border-radius: 14px;
  overflow: hidden;
}
h2, h3 { color: #1d2b45; letter-spacing: -.025em; }
.cn-hero {
  position: relative;
  isolation: isolate;
  overflow: hidden;
  margin: 0 0 1.5rem;
  padding: 27px 30px;
  border: 1px solid rgba(172, 197, 255, .17);
  border-radius: 23px;
  background: linear-gradient(112deg, #101a31 0%, #192b4d 57%, #263969 100%);
  color: #f7f9ff;
  box-shadow: 0 18px 42px rgba(19, 34, 65, .16);
}
.cn-hero:after {
  position: absolute;
  z-index: -1;
  top: -190px;
  right: -80px;
  width: 470px;
  height: 470px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(102, 143, 255, .28), rgba(91, 96, 204, .08) 48%, transparent 70%);
  content: "";
}
.cn-hero-row { display: flex; align-items: flex-start; justify-content: space-between; gap: 20px; }
.cn-kicker { color: #a9bbdf; font-size: .72rem; font-weight: 750; letter-spacing: .16em; text-transform: uppercase; }
.cn-title { margin: 7px 0 5px; color: #fff !important; font-size: clamp(1.8rem, 3vw, 2.45rem); font-weight: 760; letter-spacing: -.055em; line-height: 1.12; }
.cn-subtitle { margin: 0; color: #bfcee8; font-size: .94rem; }
.cn-status {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  margin-top: 4px;
  padding: 8px 12px;
  border: 1px solid rgba(191, 212, 255, .2);
  border-radius: 999px;
  background: rgba(255, 255, 255, .08);
  color: #e2eaff;
  font-size: .72rem;
  font-weight: 700;
  letter-spacing: .06em;
  white-space: nowrap;
}
.cn-status:before { width: 7px; height: 7px; border-radius: 50%; background: #55dfb4; content: ""; box-shadow: 0 0 10px rgba(85, 223, 180, .75); }
.cn-empty {
  padding: 25px 28px;
  border: 1px solid #e3eaf4;
  border-radius: 18px;
  background: rgba(255, 255, 255, .78);
  color: #52627b;
  box-shadow: 0 8px 24px rgba(27, 45, 80, .04);
}
.cn-empty strong { display: block; margin-bottom: 5px; color: #1d2b45; font-size: 1.05rem; }
.cn-report-intro {
  margin-bottom: 1rem;
  padding: 18px 20px;
  border: 1px solid #e3eaf4;
  border-radius: 16px;
  background: linear-gradient(120deg, #fff, #f3f6ff);
  box-shadow: 0 8px 24px rgba(27, 45, 80, .04);
}
.cn-report-intro strong { display: block; margin-bottom: 4px; color: #1d2b45; font-size: 1rem; }
.cn-report-intro span { color: #68778f; font-size: .88rem; }
@media(max-width: 650px) {
  .block-container { padding: 1rem 1rem 2rem; }
  .cn-hero { padding: 22px; border-radius: 18px; }
  .cn-hero-row { display: block; }
  .cn-status { margin-top: 15px; }
}
@media(max-width: 1100px) {
  .cn-hero-row { display: block; }
  .cn-status { margin-top: 14px; }
}
</style>
"""

BRAND_HEADER = """
<div class="cn-hero">
  <div class="cn-hero-row">
    <div>
      <div class="cn-kicker">Bitcoin investigation workspace</div>
      <div class="cn-title">Cryptonome</div>
      <p class="cn-subtitle">Explainable transaction intelligence, built for local analysis.</p>
    </div>
    <div class="cn-status">PRIVATE · OFFLINE</div>
  </div>
</div>
"""


@st.cache_resource(show_spinner=False)
def run_analysis(tx_paths: tuple, net_paths: tuple, cfg_path: str | None,
                 synthetic_geoip_path: str | None = None):
    cfg = load_config(cfg_path) if cfg_path else Config()
    resolver = (GeoIPResolver(synthetic_geoip_path, cfg.geoip_asn_db, synthetic=True)
                if synthetic_geoip_path else None)
    return analyze_files(list(tx_paths), list(net_paths) or None, cfg, resolver=resolver)


def _storage_dir() -> Path:
    configured = os.environ.get("CRYPTONOME_DATA_DIR")
    if configured:
        root = Path(configured).expanduser()
    elif os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        root /= Path("Cryptonome") / "dashboard"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        root /= Path("cryptonome") / "dashboard"
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(content)
            temp_path = Path(temp.name)
        os.replace(temp_path, path)
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def _load_dashboard_state() -> dict:
    if "dashboard_saved_state" in st.session_state:
        return st.session_state["dashboard_saved_state"]
    try:
        path = _storage_dir() / "dashboard_state.json"
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if not isinstance(state, dict):
            raise ValueError("saved dashboard state must be a JSON object")
    except (OSError, ValueError) as exc:
        st.sidebar.warning(f"Could not restore saved dashboard settings: {exc}")
        state = {}
    st.session_state["dashboard_saved_state"] = state
    return state


def _save_dashboard_state(state: dict) -> None:
    content = json.dumps(state, indent=2).encode("utf-8")
    _atomic_write(_storage_dir() / "dashboard_state.json", content)
    st.session_state["dashboard_saved_state"] = state


def _synthetic_demo_inputs() -> tuple[tuple[str, ...], tuple[str, ...], str]:
    cached = st.session_state.get("synthetic_demo_inputs")
    if cached:
        return cached
    from cryptonome.synth import generate, write_dataset

    directory = _storage_dir() / "synthetic-demo"
    directory.mkdir(parents=True, exist_ok=True)
    paths = write_dataset(generate(seed=7, n_wallets=120, days=14), directory, extra_formats=False)
    cached = ((str(paths["transactions"]),), (str(paths["network"]),), str(paths["geoip"]))
    st.session_state["synthetic_demo_inputs"] = cached
    return cached


def _bundled_sample_paths() -> tuple[str, str] | None:
    data_dir = Path(__file__).resolve().parents[3] / "data"
    tx_path = data_dir / "transactions.csv"
    net_path = data_dir / "network.csv"
    if tx_path.is_file() and net_path.is_file():
        return str(tx_path), str(net_path)
    return None


def _save_uploads(files, tag: str) -> tuple:
    out = []
    directory = _storage_dir() / "uploads"
    for f in files or []:
        ext = Path(f.name).suffix.lower()
        if ext not in ALLOWED:
            st.warning(f"Skipped {f.name}: unsupported type {ext}")
            continue
        content = f.getvalue()
        digest = hashlib.sha256(content).hexdigest()
        p = directory / f"{tag}_{digest}{ext}"
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            _atomic_write(p, content)
        out.append(str(p))
    return tuple(out)


def _restored_uploads(saved: dict, key: str) -> tuple:
    paths = saved.get(key, ())
    if not isinstance(paths, (list, tuple)):
        st.sidebar.warning(f"Saved upload list '{key}' is invalid and was ignored.")
        return ()
    restored = tuple(path for path in paths if isinstance(path, str) and Path(path).is_file())
    if len(restored) != len(paths):
        st.sidebar.warning("Some saved uploads could not be found; upload those files again.")
    return restored


def sidebar():
    saved = _load_dashboard_state()
    st.sidebar.title("Cryptonome")
    st.sidebar.caption("Offline · Explainable · Investigator-ready")
    source = saved.get("source")
    source_index = SOURCES.index(source) if source in SOURCES else 0
    src = st.sidebar.radio("Data source", SOURCES, index=source_index, key="dashboard_data_source")
    tx, net = (), ()
    if src != "Local paths":
        saved["bundled_sample"] = False
    if src == "Upload files":
        try:
            uploaded_tx = _save_uploads(
                st.sidebar.file_uploader("Transactions (CSV/JSON/XML)", accept_multiple_files=True), "tx"
            )
            uploaded_net = _save_uploads(
                st.sidebar.file_uploader("Network logs (CSV/JSON/XML)", accept_multiple_files=True), "net"
            )
        except OSError as exc:
            st.sidebar.error(f"Could not save uploaded files locally: {exc}")
            st.stop()
        tx = uploaded_tx or _restored_uploads(saved, "upload_tx")
        net = uploaded_net or _restored_uploads(saved, "upload_net")
        if uploaded_tx:
            saved["upload_tx"] = uploaded_tx
        if uploaded_net:
            saved["upload_net"] = uploaded_net
        if not uploaded_tx and not uploaded_net and (tx or net):
            st.sidebar.caption(f"Restored saved uploads · {len(tx)} transaction, {len(net)} network file(s)")
    elif src == "Local paths":
        saved_tx = os.environ.get("CRYPTONOME_TX") or saved.get("local_tx", "")
        saved_net = os.environ.get("CRYPTONOME_NET") or saved.get("local_net", "")
        if not saved_tx and not saved_net:
            sample_paths = _bundled_sample_paths()
            if sample_paths:
                saved_tx, saved_net = sample_paths
                saved["local_tx"], saved["local_net"] = sample_paths
                saved["bundled_sample"] = True
        if not st.session_state.get("_dashboard_path_widgets_initialized"):
            st.session_state["dashboard_local_tx"] = saved_tx
            st.session_state["dashboard_local_net"] = saved_net
            st.session_state["_dashboard_path_widgets_initialized"] = True
        t = st.sidebar.text_input("Transaction file(s), os.pathsep-separated", key="dashboard_local_tx")
        n = st.sidebar.text_input("Network file(s), os.pathsep-separated", key="dashboard_local_net")
        tx = tuple(p for p in t.split(os.pathsep) if p.strip())
        net = tuple(p for p in n.split(os.pathsep) if p.strip())
        if saved.get("bundled_sample") and (t != saved_tx or n != saved_net):
            saved["bundled_sample"] = False
        if saved.get("bundled_sample"):
            st.sidebar.warning("Using bundled synthetic sample files because no saved local paths were found.")
    else:
        st.sidebar.warning(
            "Demo only: wallet addresses, transactions, network observations, and GeoIP data are synthetic. "
            "They are kept separate from your real files and are not investigation evidence."
        )
        tx = ("__synthetic_demo__",)
    cfg_path = os.environ.get("CRYPTONOME_CONFIG") or saved.get("config_path") or None
    saved["source"] = src
    if src == "Local paths":
        saved["local_tx"] = t
        saved["local_net"] = n
    saved["config_path"] = cfg_path
    try:
        _save_dashboard_state(saved)
    except OSError as exc:
        st.sidebar.error(f"Could not save dashboard settings locally: {exc}")
    go = st.sidebar.button("Run analysis", type="primary")
    return tx, net, cfg_path, go, src


def sev_filter():
    return st.multiselect("Severity", SEVERITIES[:3], default=SEVERITIES[:3])


def tab_overview(res):
    m = res.meta
    top = st.columns(3)
    top[0].metric("Wallets scored", f"{m['wallets_scored']:,}", f"of {m['wallets_total']:,}")
    top[1].metric("Transactions", f"{m['transactions']:,}")
    top[2].metric("Matched network IPs", f"{m['ip_addresses']:,}")
    risk = st.columns(2)
    risk[0].metric("Critical / High", f"{m['severity_counts']['critical']} / {m['severity_counts']['high']}")
    risk[1].metric("Medium alerts", m["severity_counts"]["medium"])
    model = m["model"]
    with st.container(border=True):
        st.subheader("Model status")
        status_columns = st.columns(2)
        status_columns[0].metric("Training", model["training"].capitalize())
        status_columns[1].metric("Scorable wallets", f"{model['available_wallets']} / {model['required_wallets']} required")
        st.caption(f"Method: {model['method']}. {model['reason'] or 'Machine-learning model trained successfully.'}")
    if m.get("geoip_synthetic"):
        st.warning("GeoIP/ASN enrichment is using a synthetic database (fictional countries/ASNs). "
                   "Set `geoip_db` in the config for real offline data.")
    for w in m.get("warnings", []):
        if w != model.get("reason"):
            st.warning(w)
    for r in res.reports:
        if r.dropped or r.warnings:
            st.info(f"{r.kind} ingestion: dropped {r.dropped or 'nothing'}; {'; '.join(r.warnings)}")
    st.subheader("Graph evolution")
    gg = pd.DataFrame(res.timeline.get("graph_growth", []))
    if len(gg) > 1:
        gg["time_utc"] = pd.to_datetime(gg["t"], unit="s", utc=True)
        st.line_chart(gg.set_index("time_utc")[["tx", "wallets"]], alt="Cumulative transactions and wallets over time")
    elif len(gg) == 1:
        point = gg.iloc[0]
        st.info("Trend unavailable: all transactions share one timestamp. Showing the available graph snapshot.")
        st.caption(
            f"{pd.to_datetime(point['t'], unit='s', utc=True):%Y-%m-%d %H:%M:%S UTC} · "
            f"{int(point['tx']):,} transactions · {int(point['wallets']):,} wallets"
        )
    else:
        st.caption("Graph evolution is unavailable because timeline analysis was disabled.")
    st.caption("Risk scores are investigation indicators, not proof of identity, control, or wrongdoing.")


def tab_wallet_intelligence(res):
    if res.scores.empty:
        st.info("No wallets meet the minimum transaction threshold; no risk scores were generated.")
        return
    wallet_data = res.scores[["risk", "confidence", "severity", "rank", "hot_groups"]].join(
        res.features[["n_tx", "n_out_tx", "n_in_tx", "fan_in", "fan_out", "total_sent_btc", "total_recv_btc"]]
    )
    st.dataframe(wallet_data.reset_index(), width="stretch", hide_index=True,
                 alt="Wallet scores and transaction behavior")


def tab_behavioral_drift(res):
    if res.features.empty:
        st.info("No wallet features are available.")
        return
    columns = ["n_tx", "tx_per_day", "drift_rate", "drift_amount", "burst_1h", "fast_gap_ratio", "passthrough"]
    drift = res.features[columns].sort_values(["drift_rate", "drift_amount"], ascending=False).head(100)
    st.caption("Behavioral metrics describe observed transaction patterns; they do not establish intent.")
    st.dataframe(drift.reset_index(), width="stretch", hide_index=True, alt="Wallet behavioral drift indicators")


def tab_graph_analysis(res):
    graph = res.meta["graph"]
    counts = st.columns(2)
    counts[0].metric("Graph nodes", graph["nodes"])
    counts[1].metric("Graph edges", graph["edges"])
    if res.edges.empty:
        st.info("No validated transaction edges are available for graph analysis.")
        return
    st.subheader("Largest transaction flows")
    flows = res.edges.nlargest(100, "amount_btc")[["txid", "src", "dst", "amount_btc", "ts"]]
    st.dataframe(flows, width="stretch", hide_index=True, alt="Largest wallet-to-wallet transaction flows")


def tab_network_intelligence(res):
    m = res.meta
    linked = m["network_txids_matched"]
    total = m["network_txids"]
    if not m["network_observations"]:
        st.warning("Network evidence: NOT AVAILABLE. Network analysis is optional and was not performed.")
        st.info("Shared-IP analysis: NOT PERFORMED. No network-based conclusions were generated.")
    elif not linked:
        st.warning("Network observations were loaded, but none match the transaction TXIDs.")
        st.info("Shared-IP analysis: NOT AVAILABLE. Provide authorized observations for these exact transactions.")
    else:
        st.metric("Matched network TXIDs", f"{linked} / {total}")
        st.metric("Matched network observations", f"{m['network_observations_matched']} / {m['network_observations']}")
        if linked < total:
            st.warning("Coverage is partial; unmatched observations are excluded from wallet/IP links.")
        shared = m.get("shared_infrastructure", [])
        if shared:
            st.subheader("Shared infrastructure (one IP → several wallets)")
            st.dataframe(
                pd.DataFrame([{k: v for k, v in row.items() if k != "wallets"} |
                              {"example": row["wallets"][0]} for row in shared]),
                width="stretch", hide_index=True, alt="Shared origin IPs linked to multiple wallets",
            )
        else:
            st.info("No shared origin-IP pattern was found among the TXID-linked observations.")
    st.caption("Observed peer IPs may be relays; they do not identify or prove control of a wallet.")


def tab_alerts(res):
    if res.scores.empty:
        st.info("Insufficient transaction data: no wallets were scored and no alerts were generated.")
        return
    if len(res.scores):
        hist, edges = np.histogram(res.scores["risk"], bins=20, range=(0, 1.0))
        st.subheader("Risk score distribution")
        st.bar_chart(pd.DataFrame({"wallets": hist}, index=[f"{edge:.2f}" for edge in edges[:-1]]),
                     alt="Distribution of wallet risk scores")
    sev = sev_filter()
    df = res.alerts_frame()
    if len(df):
        df = df[df["severity"].isin(sev)]
        st.dataframe(df, width="stretch", hide_index=True,
                     column_config={"risk": st.column_config.ProgressColumn("risk", min_value=0, max_value=1, format="%.2f"),
                                    "confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f")},
                     alt="Wallets that crossed configured alert thresholds")
    else:
        st.info("No alerts above the medium threshold. Scored wallets remain available in Wallet Intelligence.")


def _fmt_t(t):
    return pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m-%d %H:%M")


def tab_investigate(res):
    if res.scores.empty:
        st.info("Investigation path unavailable: no wallets met the minimum transaction threshold.")
        return
    opts = [a["wallet"] for a in res.alerts]
    labels = {a["wallet"]: f"#{a['rank']}  {a['wallet']}  [{a['severity']}]" for a in res.alerts}
    pick = st.selectbox("Alert", opts, format_func=lambda w: labels.get(w, w)) if opts else None
    typed = st.text_input("…or look up any scored wallet address", "").strip()
    wallet = typed or pick
    if not wallet:
        st.info("No alerts to investigate.")
        return
    a = next((x for x in res.alerts if x["wallet"] == wallet), None) or explain_wallet(res, wallet)
    if a is None:
        st.error("Wallet not found among scored wallets (needs at least "
                 f"{res.cfg.min_tx_for_scoring} transactions).")
        return
    c = st.columns(4)
    c[0].metric("Risk", f"{a['risk']:.2f}", a["severity"])
    c[1].metric("Confidence", f"{a['confidence']:.0%}")
    c[2].metric("Rank", f"#{a['rank']}")
    c[3].metric("Transactions", a["n_tx"])
    st.caption(f"Active {_fmt_t(a['first_seen'])} → {_fmt_t(a['last_seen'])} UTC")
    l, r = st.columns([3, 2])
    with l:
        st.subheader("Why it was flagged")
        if a["reasons"]:
            for i, x in enumerate(a["reasons"], 1):
                st.markdown(f"**{i}.** {x['text']}  \n<small>{x['group']} signal · contribution {x['contribution']:.2f}</small>",
                            unsafe_allow_html=True)
        else:
            st.write("No single dominant signal - flagged on a combination of weak signals.")
    with r:
        st.subheader("Signal groups")
        st.bar_chart(pd.Series(a["groups"], name="signal"))
    st.subheader("Risk timeline")
    ser = res.timeline.get("wallets", {}).get(wallet)
    if ser:
        t = pd.DataFrame(ser).dropna(subset=["risk"])
        if len(t):
            t["date"] = pd.to_datetime(t["t"], unit="s", utc=True).dt.strftime("%m-%d")
            st.line_chart(t.set_index("date")["risk"])
    else:
        st.caption("Timeline is computed for the top alerts only.")
    st.subheader("Investigation graph")
    st.iframe(
        report.graph_page(res.ego_payload(wallet), 540),
        height=560,
        alt="Interactive wallet and transaction relationship graph",
    )
    ev = a["evidence"]
    st.subheader("Evidence")
    for line in ev["trail"]:
        st.code(line, language=None)
    if ev["origin_ips"]:
        st.markdown("**Origin IPs**")
        st.dataframe(pd.DataFrame(ev["origin_ips"]), width="stretch", hide_index=True)
    if ev["shared_ip_peers"]:
        st.markdown("**Wallets sharing an origin IP**")
        st.dataframe(pd.DataFrame([{"wallet": p["wallet"], "shared_ips": ", ".join(p["shared_ips"])} for p in ev["shared_ip_peers"]]),
                     width="stretch", hide_index=True)
    if ev["key_transactions"]:
        st.markdown("**Largest transactions**")
        k = pd.DataFrame(ev["key_transactions"])
        k["time_utc"] = k["ts"].map(_fmt_t)
        st.dataframe(k.drop(columns=["ts"]), width="stretch", hide_index=True)


def tab_report(res):
    st.markdown(
        '<div class="cn-report-intro"><strong>Your investigation package</strong>'
        '<span>Built locally and ready to download. The interactive HTML report is self-contained and works offline.</span></div>',
        unsafe_allow_html=True,
    )
    package = st.session_state.get("report_package")
    if package is None or package["analysis_id"] != id(res):
        with st.spinner("Generating self-contained report package…"):
            d = Path(tempfile.mkdtemp(prefix="cryptonome_rep_"))
            html = report.write_html(res, d / "report.html").read_bytes()
            data = report.write_json(res, d / "report.json").read_bytes()
            alerts = report.write_csv(res, d / "alerts.csv").read_bytes()
            package = {"analysis_id": id(res), "html": html, "json": data, "csv": alerts}
            st.session_state["report_package"] = package
    st.success(f"Report package ready · interactive HTML is {len(package['html']) / 1024:.0f} KB.")
    cols = st.columns(3)
    cols[0].download_button("Download offline report", package["html"], "cryptonome_report.html", "text/html",
                            width="stretch", help="Interactive, self-contained HTML; no internet required.")
    cols[1].download_button("Download full data", package["json"], "cryptonome_report.json", "application/json",
                            width="stretch")
    cols[2].download_button("Download alerts", package["csv"], "cryptonome_alerts.csv", "text/csv",
                            width="stretch")
    st.caption("Alerts are investigative leads, not findings of wrongdoing. Final assessment is human-led.")


def main():
    st.set_page_config(page_title="Cryptonome", page_icon="🔎", layout="wide")
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)
    st.markdown(BRAND_HEADER, unsafe_allow_html=True)
    tx, net, cfg_path, go, source = sidebar()
    if not tx:
        st.session_state.pop("res", None)
        st.session_state.pop("key", None)
        if go:
            st.sidebar.warning("Choose transaction files or select Synthetic demo before running analysis.")
    key = (source, tx, net, cfg_path)
    if tx and (go or (st.session_state.get("key") != key and st.session_state.get("auto", True))):
        st.session_state["auto"] = True
        with st.spinner("Ingesting, building graph, training models, explaining…"):
            try:
                synthetic_geoip_path = None
                analysis_tx, analysis_net = tx, net
                if source == "Synthetic demo":
                    analysis_tx, analysis_net, synthetic_geoip_path = _synthetic_demo_inputs()
                result = run_analysis(analysis_tx, analysis_net, cfg_path, synthetic_geoip_path)
                saved = st.session_state.get("dashboard_saved_state", {})
                if source == "Synthetic demo" or saved.get("bundled_sample"):
                    result.meta["synthetic_demo"] = True
                st.session_state["res"] = result
                st.session_state["key"] = key
            except Exception as e:           # surface a readable message instead of a stack trace
                st.error(f"Analysis failed: {e}")
                st.stop()
    res = st.session_state.get("res")
    if res is None:
        st.markdown(
            '<div class="cn-empty"><strong>Start an investigation</strong>'
            'Choose local transaction files or upload a dataset from the sidebar, then run analysis.</div>',
            unsafe_allow_html=True,
        )
        st.stop()
    if res.meta.get("synthetic_demo"):
        st.warning(
            "SYNTHETIC DEMO DATA — all transactions, wallets, network observations, and GeoIP values are fabricated. "
            "Use this only to preview features; do not treat these results as real evidence."
        )
    tab_names = [
        "Overview", "Wallet Intelligence", "Behavioral Drift", "Graph Analysis",
        "Risk Analysis", "Network Intelligence", "Investigation Path", "Reports",
    ]
    tabs = st.tabs(tab_names)
    renderers = [
        tab_overview, tab_wallet_intelligence, tab_behavioral_drift, tab_graph_analysis,
        tab_alerts, tab_network_intelligence, tab_investigate, tab_report,
    ]
    for tab, render in zip(tabs, renderers):
        with tab:
            render(res)


main()
