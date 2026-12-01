# Architecture notes

The installable Python package lives under `src/cryptonome/`. The Streamlit dashboard is the interface; ingestion, analysis, investigation, and report data are implemented in Python. `dashboard/static/graph.js` renders the Python-generated graph payload and handles browser interaction.

**Input path.** `readers.read_records` decodes local CSV/TSV, JSON/JSONL, and XML files. `ingest` normalizes transaction and network records, validates row-level fields, and records dropped-row reasons in `IngestReport`. Optional remote collection is isolated under `cryptonome.sources`; it is not part of the default offline analysis path.

**Analysis path.** `enrich` performs offline GeoIP/ASN enrichment. `graph` builds the unified investigation graph and provides graph queries. `features` computes wallet behavior features, and `models` trains/scores the anomaly ensemble. `scoring` owns score fusion, explicit fallback thresholds, and severity. `investigation` prepares explanations, alerts, and cumulative risk timelines. `pipeline` coordinates these components and returns `AnalysisResult`.

**Presentation path.** `dashboard/app.py` renders Streamlit pages; `dashboard/state.py` handles local dashboard settings and uploads. `report` writes JSON, CSV, and self-contained HTML while preserving the static graph assets.

**Graph.** Nodes `w:` wallet, `t:` tx, `i:` IP, `a:` ASN. Edges: wallet→tx (spend), tx→wallet (pay), IP→tx (seen; `origin=True` for the earliest sighting), IP→ASN. Wallet-to-wallet flow graph is a projection (`graph.wallet_projection`).

**Scoring.** `ensemble anomaly = 0.6·ECDF(IF) + 0.4·ECDF(AE)`; ECDFs are taken against the training score distribution so the model can score other time windows. `fusion` = weighted mean over four groups of `1-exp(-mean(top-2 robust z)/3)`. `risk = 0.7·anomaly + 0.3·fusion + cluster_boost`. `confidence = 0.5·(1-|IF-AE|) + 0.5·min(hot_groups/2, 1)`.

**Cluster corroboration.** For each origin IP shared by ≥3 wallets, members move `cluster_boost` (0.8) of the way toward the mean of the cluster's top-3 risks.

**Attribution.** Sampled Shapley values (12 antithetic permutations, baseline = population median = 0 after robust scaling) for both models, weighted by ensemble weights - additive, so contributions sum to the score gap to baseline. Only features that are *above* the population median can appear as reasons.

**Risk timeline.** The trained model re-scores features computed on cumulative windows (10 by default), using the same ECDF reference.

**Extending.** Add a feature: one `FeatureSpec` in `schema.py` + one column in `features.py`. Add a file format in `readers.read_records` and cover its normalization through `ingest` tests.
