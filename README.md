# Cryptonome

### AI-Powered Monitoring & Analysis of Bitcoin Transaction Traffic

**Smart India Hackathon 2026 · Problem Statement SIH26146**
Blockchain & Cybersecurity · Team **Code Gease**

*Offline-first. Explainable. Investigator-ready.*

Cryptonome is a Bitcoin transaction analysis and investigation platform that combines blockchain activity with authorized network observations to build a unified investigation graph.

It uses graph analytics, behavioral feature engineering, anomaly detection, and cross-layer evidence to identify unusual wallet activity and rank investigative leads.

**Cryptonome is designed to help investigators move from “What moved?” to “What patterns deserve investigation?”**

> Offline analysis. Explainable alerts. Human-led investigations.

> P.s- Special thanks to my hackathon team Code Gease

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Run the Dashboard](#run-the-dashboard)
- [Analyze Your Own Data](#analyze-your-own-data)
- [Fetch Public Bitcoin Data](#fetch-public-bitcoin-data)
- [Enrich Data from Your Own Node](#enrich-data-from-your-own-node)
- [Supported Input Formats](#supported-input-formats)
- [Detection & Explainability](#detection--explainability)
- [Experimental Results](#experimental-results)
- [Optional Integrations](#optional-integrations)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Security & Responsible Use](#security--responsible-use)
- [Limitations](#limitations)
- [Contributing](#contributing)

---

## Overview

Bitcoin's public ledger provides transaction relationships, amounts, and timestamps, but it does not directly reveal the network context in which transactions were observed.

Cryptonome brings together two complementary data layers:

| Blockchain layer | Network layer |
|---|---|
| Wallet addresses | Source and destination IPs |
| Transaction IDs (TXIDs) | Ports and connection observations |
| Transaction amounts | Connection timestamps |
| Transaction timestamps | GeoIP and ASN metadata |

These observations are combined into a unified graph connecting wallets, transactions, IP addresses, and autonomous systems.

Cryptonome then analyzes transaction behavior, graph structure, temporal patterns, and network metadata to produce ranked alerts with supporting evidence.

### Design principles

- **Offline-first:** Core analysis runs locally without internet access at runtime.
- **Explainable:** Alerts include evidence and human-readable signal explanations.
- **Multi-layered:** Blockchain, temporal, network, and graph signals are analyzed together.
- **Investigator-oriented:** Outputs include ranked leads, timelines, and link-analysis views.
- **Privacy-conscious:** Network observations should come from authorized sources.
- **Human-in-the-loop:** Anomaly scores are investigative indicators, not proof of wrongdoing.

---

## Key Features

### Unified investigation graph

Connects wallet, transaction, IP, and ASN observations into a single graph for relationship analysis.

### Multi-layer anomaly detection

Combines behavioral features with:

- Isolation Forest
- Autoencoder-based anomaly scoring
- Cross-layer signal fusion
- Cluster corroboration

### Explainable alerts

Each alert can include risk and confidence scores, signal contributions, plain-language explanations, evidence trails, and a risk timeline.

### Interactive graph analysis

Explore transaction relationships through interactive HTML reports and JavaScript graph visualizations.

### Offline investigation workflow

Analyze local CSV, JSON, TSV, JSONL, and XML files without requiring network access during the analysis process.

### Flexible data sources

Use synthetic datasets, public blockchain transaction data, challenge datasets, or authorized observations from a Bitcoin node you operate.

Network observations are linked to transactions by exact TXID. For real investigations, use authorized node observations captured for the same transactions; unrelated or synthetic network files cannot support wallet/IP links. Unmatched records are reported as unavailable evidence, not as proof that shared infrastructure is absent. A peer IP is a relay observation and does not by itself identify or prove control of a wallet.

Transaction ingestion validates TXID format, timestamps, amounts, addresses, and duplicate rows locally; it does not independently confirm transactions against the Bitcoin network. Model training requires at least 20 scorable wallets. Smaller samples use transparent threshold-based scoring, while samples with no scorable wallets receive no risk scores. Trend analysis requires multiple transaction timestamps; a single-time snapshot is shown without a trend.

The dashboard's **Synthetic demo** source generates a separate, clearly labeled example with matching transaction and network records. It is for previewing dashboard features only; its wallet, network, and GeoIP data are fabricated and must not be mixed with or treated as real investigation evidence.

The dashboard remembers the selected data source and local file paths, and keeps uploaded datasets in local app storage so they can be restored after closing and reopening the dashboard. On restart, the analysis is run again from those saved inputs. If no local paths have been saved yet, it pre-fills the bundled `data/transactions.csv` and `data/network.csv` sample and labels the results synthetic; replace these with authorized investigation files before relying on them. By default, dashboard files are stored under `%LOCALAPPDATA%\Cryptonome\dashboard` on Windows or `~/.local/share/cryptonome/dashboard` on Linux/macOS; set `CRYPTONOME_DATA_DIR` to use a different local folder. These files remain on your device.

---

## How It Works

```text
             Blockchain Data              Network Observations
           wallets · TXIDs · amounts      IPs · ports · timestamps
                     │                            │
                     └────────────┬───────────────┘
                                  ▼
                       Ingestion & Normalization
                                  │
                                  ▼
                           GeoIP / ASN Enrichment
                                  │
                                  ▼
                       Unified Investigation Graph
                      wallet ─ transaction ─ IP ─ ASN
                                  │
                    ┌─────────────┴─────────────┐
                    ▼                           ▼
             Feature Engineering        Graph Analysis
                    │                           │
                    └─────────────┬─────────────┘
                                  ▼
                        Anomaly Detection
                   Isolation Forest + Autoencoder
                                  │
                                  ▼
                      Signal Fusion & Ranking
                                  │
                                  ▼
                         Explainable Alerts
                                  │
                 ┌────────────────┼────────────────┐
                 ▼                ▼                ▼
            HTML Report      JSON / CSV      Dashboard
```

---

## Architecture

Cryptonome separates ingestion, enrichment, graph construction, feature extraction, modeling, and reporting into modular Python components.

| Component | Responsibility |
|---|---|
| `readers.py` | Read supported local CSV, TSV, JSON, JSONL, and XML formats |
| `ingest.py` | Normalize transactions and network observations and report invalid rows |
| `enrich.py` | Enrich observations with GeoIP and ASN context |
| `graph.py` | Build and operate on the unified investigation graph |
| `features.py` | Extract behavioral and graph-based features |
| `models.py` | Anomaly detection models |
| `explain.py` | Explain model and signal contributions |
| `scoring.py` | Fuse model and behavioral signals and apply risk/severity rules |
| `investigation.py` | Build alert explanations and cumulative risk timelines |
| `pipeline.py` | Coordinate the analysis workflow and result |
| `report.py` | Generate analytical reports |
| `schema.py` | Define data structures and feature schemas |
| `synth.py` | Generate synthetic data for demonstrations |
| `cli.py` | Command-line interface |
| `config.py` | Load and validate configuration |
| `dashboard/app.py` | Local interactive dashboard |
| `dashboard/state.py` | Persist local dashboard settings and uploads |
| `sources/` | Optional Esplora transaction retrieval and node-capture enrichment |

The graph JavaScript asset handles browser rendering and interaction only; graph construction, analytics, risk scoring, and report data are produced by Python.

Detailed architecture documentation: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## Quick Start

### Requirements

- Python 3.10 or newer; Python 3.12 is used in the Windows dashboard example
- Git
- Core Python dependencies listed in `requirements.txt`

### 1. Clone the repository

```bash
git clone https://github.com/adityasinghrathore0807-ind/Code-Gease.git
cd Code-Gease
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.ven
