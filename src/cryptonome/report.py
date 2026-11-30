"""One-click report generation: interactive self-contained HTML, JSON and CSV.

The HTML file embeds all data, the graph renderer (and D3 if vendored) - no network access needed to
open it, and no data ever leaves the machine. All dynamic text is inserted with textContent.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .pipeline import AnalysisResult

STATIC = Path(__file__).parent / "dashboard" / "static"


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    return o


def script_safe_json(obj) -> str:
    """JSON that is safe inside <script type="application/json"> (no </script>, no <!--)."""
    return json.dumps(to_jsonable(obj), separators=(",", ":"), ensure_ascii=True) \
        .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _read_static(name: str) -> str:
    p = STATIC / name
    return p.read_text(encoding="utf-8") if p.exists() else ""


def vendor_d3() -> str:
    return _read_static("vendor/d3.min.js")


def build_payload(res: AnalysisResult, n_graphs: int | None = None) -> dict:
    n_graphs = res.cfg.report_graphs if n_graphs is None else n_graphs
    graphs = {a["wallet"]: res.ego_payload(a["wallet"]) for a in res.alerts[:n_graphs]}
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "version": __version__,
        "meta": res.meta,
        "ingest": [r.to_dict() for r in res.reports],
        "alerts": res.alerts,
        "graphs": graphs,
        "timeline": res.timeline,
        "config": res.cfg.to_dict(),
    }


def write_json(res: AnalysisResult, path) -> Path:
    p = Path(path)
    p.write_text(json.dumps(to_jsonable(build_payload(res)), indent=1))
    return p


def write_csv(res: AnalysisResult, path) -> Path:
    p = Path(path)
    res.alerts_frame().to_csv(p, index=False)
    return p


def graph_page(payload: dict, height: int = 540) -> str:
    """Minimal standalone HTML page that renders one graph payload (used by the Streamlit dashboard)."""
    d3 = vendor_d3()
    return ("<!doctype html><meta charset='utf-8'><body style='margin:0'><div id='g'></div>"
            + (f"<script>{d3}</script>" if d3 else "")
            + f"<script>{_read_static('graph.js')}</script>"
            + f"<script id='d' type='application/json'>{script_safe_json(payload)}</script>"
            + f"<script>CryptonomeGraph.render(document.getElementById('g'),JSON.parse(document.getElementById('d').textContent),{{height:{int(height)}}});</script>")


def write_html(res: AnalysisResult, path, n_graphs: int | None = None) -> Path:
    payload = build_payload(res, n_graphs)
    html = (HTML_TEMPLATE
            .replace("__D3__", f"<script>{vendor_d3()}</script>" if vendor_d3() else "")
            .replace("__GRAPH_JS__", _read_static("graph.js"))
            .replace("__DATA__", script_safe_json(payload)))
    p = Path(path)
    p.write_text(html, encoding="utf-8")
    return p


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cryptonome - Investigation Report</title>
<style>
:root{color-scheme:light;--bg:#f3f6fb;--card:#fff;--ink:#17243b;--mute:#68778f;--line:#e3eaf4;--accent:#315bd5;
--crit:#d94b62;--high:#e87943;--med:#c58d1a;--low:#64748b}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 12% 0%,rgba(80,130,255,.09),transparent 36rem),var(--bg);color:var(--ink);font:14px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}
header{position:relative;isolation:isolate;overflow:hidden;background:linear-gradient(112deg,#101a31 0%,#192b4d 57%,#263969 100%);color:#fff;padding:28px 30px}
header:after{position:absolute;z-index:-1;top:-210px;right:-70px;width:500px;height:500px;border-radius:50%;background:radial-gradient(circle,rgba(102,143,255,.3),rgba(91,96,204,.08) 48%,transparent 70%);content:""}
.hero{display:flex;max-width:1540px;margin:0 auto;align-items:center;justify-content:space-between;gap:24px}
.brand{min-width:0}.eyebrow{color:#a9bbdf;font-size:11px;font-weight:750;letter-spacing:.17em;text-transform:uppercase}
header h1{margin:7px 0 3px;font-size:clamp(24px,3vw,34px);letter-spacing:-.05em;line-height:1.15}
header h1 span{color:#bac9e5;font-size:.57em;font-weight:450;letter-spacing:-.015em}
header p{margin:6px 0 0;color:#c5d2e8;font-size:13px}
.hero-status{flex:0 0 auto;padding:9px 13px;border:1px solid rgba(191,212,255,.22);border-radius:999px;background:rgba(255,255,255,.08);color:#e2eaff;font-size:11px;font-weight:700;letter-spacing:.07em}
.hero-status:before{display:inline-block;width:7px;height:7px;margin:0 8px 1px 0;border-radius:50%;background:#55dfb4;content:"";box-shadow:0 0 10px rgba(85,223,180,.75)}
#gen{max-width:1540px;margin:16px auto 0;color:#aabbd8;font-size:11px;overflow-wrap:anywhere}
main{max-width:1600px;margin:0 auto;padding:24px 26px 48px}
.banner{background:#fff7e6;border:1px solid #f4d28a;color:#76500a;padding:10px 14px;border-radius:12px;margin-bottom:12px;font-size:13px;box-shadow:0 4px 14px rgba(66,48,9,.035)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:13px;margin-bottom:18px}
.kpi{position:relative;overflow:hidden;background:var(--card);border:1px solid var(--line);border-radius:17px;padding:15px 17px;box-shadow:0 8px 24px rgba(27,45,80,.045);transition:transform .15s ease,box-shadow .15s ease}
.kpi:before{position:absolute;top:0;left:0;width:100%;height:3px;background:linear-gradient(90deg,#315bd5,#6c63dc);content:""}
.kpi:hover{transform:translateY(-2px);box-shadow:0 12px 28px rgba(27,45,80,.085)}
.kpi b{display:block;font-size:25px;letter-spacing:-.035em;font-variant-numeric:tabular-nums}.kpi span{color:var(--mute);font-size:11px;font-weight:650;letter-spacing:.045em;text-transform:uppercase}
.layout{display:grid;grid-template-columns:minmax(330px,400px) 1fr;gap:18px;align-items:start}
@media(max-width:1000px){.layout{grid-template-columns:1fr}}
.card{background:rgba(255,255,255,.94);border:1px solid var(--line);border-radius:17px;padding:17px 18px;margin-bottom:16px;box-shadow:0 8px 24px rgba(27,45,80,.045)}
.card h3{margin:0 0 11px;font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:var(--mute)}
.tools{display:flex;gap:8px;margin-bottom:11px}.tools input,.tools select{min-width:0;flex:1;padding:9px 11px;border:1px solid var(--line);border-radius:10px;background:#fbfcff;color:var(--ink);font:inherit;outline:none}
.tools input:focus,.tools select:focus{border-color:#819bea;box-shadow:0 0 0 3px rgba(49,91,213,.1)}
#list{max-height:78vh;overflow:auto;border:1px solid var(--line);border-radius:12px;background:#fff}
.row{display:grid;grid-template-columns:34px 1fr 62px;gap:9px;padding:10px 11px;border-bottom:1px solid #edf1f7;cursor:pointer;align-items:center;transition:background .12s ease}
.row:hover{background:#f6f8ff}.row.sel{background:#edf2ff;box-shadow:inset 3px 0 var(--accent)}
.row>div{min-width:0}.row .rk{color:var(--mute);font-variant-numeric:tabular-nums;font-weight:650}.row .w{font-family:ui-monospace,Menlo,monospace;font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.row .sub{font-size:10px;color:var(--mute);margin-top:3px}
.badge{display:inline-block;padding:3px 9px;border-radius:99px;color:#fff;font-size:9px;font-weight:750;letter-spacing:.06em;text-transform:uppercase}
.critical{background:var(--crit)}.high{background:var(--high)}.medium{background:var(--med)}.low{background:var(--low)}
.bar{height:7px;background:#e8edf5;border-radius:99px;overflow:hidden}.bar i{display:block;height:100%;border-radius:inherit}
.score{font-weight:750;text-align:right;font-variant-numeric:tabular-nums}
.head{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.addr{font:650 13px ui-monospace,Menlo,monospace;word-break:break-all}
ol.reasons{margin:0;padding-left:20px}ol.reasons li{margin-bottom:11px}.contrib{color:var(--mute);font-size:11px;margin:3px 0 5px}
.grp{display:grid;grid-template-columns:100px 1fr 40px;gap:8px;align-items:center;margin:7px 0;font-size:12px}
table{border-collapse:collapse;width:100%;font-size:11px}th,td{text-align:left;padding:8px 9px;border-bottom:1px solid var(--line);vertical-align:top}
th{background:#f6f8fc;color:var(--mute);font-size:10px;font-weight:750;letter-spacing:.06em;text-transform:uppercase}tbody tr:hover{background:#f8faff}td.m{font-family:ui-monospace,Menlo,monospace;word-break:break-all}
.trail{font-family:ui-monospace,Menlo,monospace;font-size:11px;background:#f7f9fd;border:1px solid var(--line);border-radius:10px;padding:8px 10px;margin:5px 0;word-break:break-all}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:1200px){.cols{grid-template-columns:1fr}}
.muted{color:var(--mute)}footer{color:var(--mute);font-size:11px;margin-top:16px;padding:13px 15px;border:1px solid var(--line);border-radius:12px;background:rgba(255,255,255,.65)}
@media(max-width:650px){header{padding:23px 20px}.hero{align-items:flex-start;flex-direction:column;gap:14px}main{padding:16px 13px 32px}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head><body>
<header><div class="hero"><div class="brand"><div class="eyebrow">Bitcoin investigation workspace</div>
<h1>Cryptonome <span>Investigation report</span></h1>
<p>Offline. Explainable. Investigator-ready.</p></div><div class="hero-status">SELF-CONTAINED · OFFLINE</div></div>
<div id="gen"></div></header>
<main>
<div id="banners"></div><div class="kpis" id="kpis"></div>
<div class="layout"><section><div class="card"><h3>Ranked alerts</h3>
<div class="tools"><input id="q" placeholder="Search wallet…"><select id="sev"><option value="">All severities</option><option>critical</option><option>high</option><option>medium</option></select></div>
<div id="list"></div></div></section><section id="detail"></section></div>
<footer id="foot"></footer></main>
__D3__
<script>__GRAPH_JS__</script>
<script id="cn-data" type="application/json">__DATA__</script>
<script>
(function(){"use strict";
var D=JSON.parse(document.getElementById("cn-data").textContent),M=D.meta,A=D.alerts,sel=null;
function h(tag,attrs){var e=document.createElement(tag);if(attrs)for(var k in attrs){var v=attrs[k];if(v==null)continue;
 if(k==="class")e.className=v;else if(k==="text")e.textContent=v;else if(k.slice(0,2)==="on")e.addEventListener(k.slice(2),v);else e.setAttribute(k,v);}
 for(var i=2;i<arguments.length;i++){var c=arguments[i];if(c==null)continue;(Array.isArray(c)?c:[c]).forEach(function(x){if(x!=null)e.appendChild(typeof x==="object"?x:document.createTextNode(String(x)));});}return e;}
function T(t){return t==null?"-":new Date(t*1000).toISOString().slice(0,16).replace("T"," ")+"Z";}
function pct(x){return Math.round(x*100)+"%";}
function sevColor(r){return CryptonomeGraph.riskColor(r);}
function badge(s){return h("span",{class:"badge "+s,text:s});}
function bar(v,color){var i=h("i");i.style.width=Math.max(2,Math.min(100,v*100))+"%";i.style.background=color;return h("div",{class:"bar"},i);}
function table(head,rows){return h("table",null,h("tr",null,head.map(function(x){return h("th",{text:x});})),rows.map(function(r){return h("tr",null,r.map(function(c,i){return h("td",{class:(typeof c==="string"&&c.length>14)?"m":"",text:c});}));}));}
document.getElementById("gen").textContent="Generated "+D.generated_utc+" UTC · Cryptonome v"+D.version+" · data "+T(M.time_range[0])+" → "+T(M.time_range[1]);

var ban=document.getElementById("banners");
if(M.synthetic_demo)ban.appendChild(h("div",{class:"banner",text:"SYNTHETIC DEMO DATA. Transactions, wallets, network observations, and GeoIP values are fabricated and are not real investigation evidence."}));
if(M.geoip_synthetic)ban.appendChild(h("div",{class:"banner",text:"GeoIP/ASN enrichment used a synthetic database - countries and ASNs are fictional. Supply a real offline GeoIP database (geoip_db) for operational use."}));
if(M.model)ban.appendChild(h("div",{class:"banner",text:"Model status: "+M.model.status+" · "+M.model.method+" · "+M.model.available_wallets+" of "+M.model.required_wallets+" wallets required for model training."}));
if(!M.network_observations)ban.appendChild(h("div",{class:"banner",text:"Network evidence: NOT AVAILABLE. Shared-IP analysis was not performed; no network-based conclusions are generated."}));
else if(!M.network_txids_matched)ban.appendChild(h("div",{class:"banner",text:"Network evidence: NOT LINKED. No network TXIDs matched the transaction data; shared-IP analysis is unavailable."}));
(M.warnings||[]).forEach(function(w){ban.appendChild(h("div",{class:"banner",text:w}));});
D.ingest.forEach(function(r){var d=Object.keys(r.dropped).map(function(k){return r.dropped[k]+" × "+k;});
 if(d.length)ban.appendChild(h("div",{class:"banner",text:r.kind+" ingestion ("+r.source.split("/").pop()+"): dropped "+d.join("; ")}));
 r.warnings.forEach(function(w){ban.appendChild(h("div",{class:"banner",text:r.kind+": "+w}));});});

var sc=M.severity_counts,k=document.getElementById("kpis");
[["Wallets analysed",M.wallets_scored+" / "+M.wallets_total],["Transactions",M.transactions],["Network observations",M.network_observations],["Matched network IPs",M.ip_addresses],
 ["Critical / High",sc.critical+" / "+sc.high],["Medium",sc.medium],["Graph",M.graph.nodes+" nodes · "+M.graph.edges+" edges"]].forEach(function(x){
 k.appendChild(h("div",{class:"kpi"},h("b",{text:String(x[1])}),h("span",{text:x[0]})));});

function renderList(){var q=document.getElementById("q").value.trim().toLowerCase(),s=document.getElementById("sev").value,L=document.getElementById("list");L.textContent="";
 var shown=A.filter(function(a){return(!s||a.severity===s)&&(!q||a.wallet.toLowerCase().indexOf(q)>=0);});
 if(!shown.length)L.appendChild(h("div",{class:"muted",style:"padding:14px",text:"No alerts match."}));
 shown.forEach(function(a){var row=h("div",{class:"row"+(sel===a.wallet?" sel":""),onclick:function(){select(a.wallet);}},
  h("div",{class:"rk",text:"#"+a.rank}),
  h("div",null,h("div",{class:"w",title:a.wallet,text:a.wallet}),h("div",{class:"sub"},badge(a.severity)," ",(a.reasons[0]?a.reasons[0].label:"-")+" · "+a.n_tx+" tx")),
  h("div",null,h("div",{class:"score",text:a.risk.toFixed(2)}),bar(a.risk,sevColor(a.risk))));L.appendChild(row);});}
document.getElementById("q").addEventListener("input",renderList);document.getElementById("sev").addEventListener("change",renderList);

function timeline(a){var tl=D.timeline,ser=tl.wallets[a.wallet];if(!ser)return h("div",{class:"muted",text:"Timeline is computed for the top alerts only."});
 var W=520,H=150,p=28,pr=52,pts=ser.filter(function(x){return x.risk!=null;});if(pts.length<1)return h("div",{class:"muted",text:"Not enough activity yet to score."});
 var NS="http://www.w3.org/2000/svg";function s(n,at,par){var e=document.createElementNS(NS,n);for(var q in at)e.setAttribute(q,at[q]);if(par)par.appendChild(e);return e;}
 var svg=s("svg",{viewBox:"0 0 "+W+" "+H,width:"100%",role:"img","aria-label":"Risk over time"});
 var x=function(i){return p+i*(W-p-pr)/Math.max(ser.length-1,1);},y=function(v){return H-p-v*(H-2*p);};
 [["critical",D.config.severity_thresholds.critical],["high",D.config.severity_thresholds.high],["medium",D.config.severity_thresholds.medium]].forEach(function(t){
  s("line",{x1:p,x2:W-pr,y1:y(t[1]),y2:y(t[1]),stroke:"#cbd5e1","stroke-dasharray":"3 3"},svg);var tx=s("text",{x:W-pr+4,y:y(t[1])+3,"font-size":9,fill:"#94a3b8"},svg);tx.textContent=t[0];});
 s("line",{x1:p,x2:p,y1:p-6,y2:H-p,stroke:"#94a3b8"},svg);s("line",{x1:p,x2:W-pr,y1:H-p,y2:H-p,stroke:"#94a3b8"},svg);
 var d="",pen=false;ser.forEach(function(q,i){if(q.risk==null){pen=false;return;}d+=(pen?"L":"M")+x(i)+","+y(q.risk);pen=true;});
 s("path",{d:d,fill:"none",stroke:"#2563eb","stroke-width":2.2},svg);
 ser.forEach(function(q,i){if(q.risk==null)return;var c=s("circle",{cx:x(i),cy:y(q.risk),r:3.6,fill:sevColor(q.risk),stroke:"#fff"},svg);var t=s("title",{},c);t.textContent=T(q.t)+" · risk "+q.risk.toFixed(2)+" · "+q.n_tx+" tx";});
 var a0=s("text",{x:p,y:H-8,"font-size":9,fill:"#64748b"},svg);a0.textContent=T(tl.windows[0]).slice(0,10);
 var a1=s("text",{x:W-pr,y:H-8,"font-size":9,fill:"#64748b","text-anchor":"end"},svg);a1.textContent=T(tl.windows[tl.windows.length-1]).slice(0,10);return svg;}

function select(w){sel=w;renderList();var a=A.filter(function(x){return x.wallet===w;})[0],D_=document.getElementById("detail");D_.textContent="";if(!a)return;
 var maxc=Math.max.apply(null,a.reasons.map(function(r){return r.contribution;}).concat([0.01]));
 D_.appendChild(h("div",{class:"card"},h("div",{class:"head"},badge(a.severity),h("span",{class:"addr",text:a.wallet})),
  h("div",{class:"muted",style:"margin-top:6px",text:"Risk "+a.risk.toFixed(2)+" · confidence "+pct(a.confidence)+" · rank #"+a.rank+" of "+M.wallets_scored+" · "+a.n_tx+" transactions · active "+T(a.first_seen)+" → "+T(a.last_seen)})));
 var why=h("ol",{class:"reasons"});a.reasons.forEach(function(r){why.appendChild(h("li",null,h("div",{text:r.text}),h("div",{class:"contrib",text:r.group+" signal · contribution "+r.contribution.toFixed(2)}),bar(r.contribution/maxc,"#2563eb")));});
 if(!a.reasons.length)why=h("div",{class:"muted",text:"No single signal dominates - flagged on the combination of weak signals."});
 var grp=h("div");Object.keys(a.groups).forEach(function(g){grp.appendChild(h("div",{class:"grp"},h("span",{text:g}),bar(a.groups[g],sevColor(a.groups[g])),h("span",{text:a.groups[g].toFixed(2)})));});
 D_.appendChild(h("div",{class:"cols"},h("div",{class:"card"},h("h3",{text:"Why it was flagged ("+M.explain_method+" attribution)"}),why),
  h("div",{class:"card"},h("h3",{text:"Multi-signal fusion"}),grp,h("div",{class:"muted",style:"margin-top:8px;font-size:12px",
   text:a.scoring_method==="rule_based"?"Rule-based fallback · heuristic risk indicator, not a calibrated probability":"Isolation Forest "+a.if_score.toFixed(2)+" · autoencoder "+a.ae_score.toFixed(2)+" · fusion "+a.fusion.toFixed(2)+(a.cluster_boost>0.005?" · cluster boost +"+a.cluster_boost.toFixed(2):"")}),
   h("h3",{style:"margin-top:14px",text:"Risk timeline"}),timeline(a))));
 var gc=h("div");D_.appendChild(h("div",{class:"card"},h("h3",{text:"Investigation graph - wallet → transaction → IP trail"}),gc,h("div",{class:"muted",style:"margin-top:6px;font-size:12px",text:"Scroll to zoom, drag to pan, hover to isolate a node's neighbourhood, click a wallet to open its alert (if it has one)."})));
 var g=D.graphs[w];if(g)CryptonomeGraph.render(gc,g,{height:540,onSelect:function(n){if(n.kind==="wallet"&&A.some(function(x){return x.wallet===n.full;}))select(n.full);}});
 else gc.appendChild(h("div",{class:"muted",text:"Graph is embedded for the top "+Object.keys(D.graphs).length+" alerts only (see report_graphs in the config)."}));
 var ev=a.evidence,ec=h("div",{class:"card"},h("h3",{text:"Evidence"}));
 if(ev.trail.length){ec.appendChild(h("div",{class:"muted",text:"Trail (follow the money and the connection):"}));ev.trail.forEach(function(t){ec.appendChild(h("div",{class:"trail",text:t}));});}
 if(ev.origin_ips.length){ec.appendChild(h("h3",{style:"margin-top:12px",text:"Origin IPs"}));ec.appendChild(table(["IP","Country","ASN","Org","Tx","First seen","Last seen"],ev.origin_ips.map(function(i){return[i.ip,i.country,"AS"+i.asn,i.org,String(i.n_tx),T(i.first_seen),T(i.last_seen)];})));}
 if(ev.shared_ip_peers.length){ec.appendChild(h("h3",{style:"margin-top:12px",text:"Other wallets broadcasting from the same IP"}));ec.appendChild(table(["Wallet","Shared IP(s)"],ev.shared_ip_peers.map(function(p){return[p.wallet,p.shared_ips.join(", ")];})));}
 if(ev.key_transactions.length){ec.appendChild(h("h3",{style:"margin-top:12px",text:"Largest transactions"}));ec.appendChild(table(["TXID","Time (UTC)","Dir","BTC","Counterparties"],ev.key_transactions.map(function(t){return[t.txid,T(t.ts),t.direction,t.btc.toFixed(4),String(t.counterparties)];})));}
 D_.appendChild(ec);}

document.getElementById("foot").textContent="Scoring: "+(M.model?M.model.method:"model status unavailable")+" · network evidence uses only TXID-linked observations. Risk and confidence are investigative indicators, not proof of identity, control, or wrongdoing; human review is required.";
renderList();if(A.length)select(A[0].wallet);else document.getElementById("detail").appendChild(h("div",{class:"card",text:"No alerts above the medium threshold."}));
})();
</script></body></html>
"""
