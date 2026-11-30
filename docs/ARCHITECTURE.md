# Architecture notes

**Graph.** Nodes `w:` wallet, `t:` tx, `i:` IP, `a:` ASN. Edges: wallet→tx (spend), tx→wallet (pay), IP→tx (seen; `origin=True` for the earliest sighting), IP→ASN. Wallet-to-wallet flow graph is a projection (`graph.wallet_projection`).

**Scoring.** `ensemble anomaly = 0.6·ECDF(IF) + 0.4·ECDF(AE)`; ECDFs are taken against the training score distribution so the model can score other time windows. `fusion` = weighted mean over four groups of `1-exp(-mean(top-2 robust z)/3)`. `risk = 0.7·anomaly + 0.3·fusion + cluster_boost`. `confidence = 0.5·(1-|IF-AE|) + 0.5·min(hot_groups/2, 1)`.

**Cluster corroboration.** For each origin IP shared by ≥3 wallets, members move `cluster_boost` (0.8) of the way toward the mean of the cluster's top-3 risks.

**Attribution.** Sampled Shapley values (12 antithetic permutations, baseline = population median = 0 after robust scaling) for both models, weighted by ensemble weights - additive, so contributions sum to the score gap to baseline. Only features that are *above* the population median can appear as reasons.

**Risk timeline.** The trained model re-scores features computed on cumulative windows (10 by default), using the same ECDF reference.

**Extending.** Add a feature: one `FeatureSpec` in `schema.py` + one column in `features.py`. Add a format: one branch in `ingest.read_records`.
