# MedGuard — Healthcare Fraud Intelligence System

An end-to-end Medicare fraud detection and investigation system built on real CMS public data. Combines anomaly detection, graph neural networks, causal impact estimation, and AI-powered investigation briefs.

## What This Project Does

MedGuard processes **58 million+ real Medicare billing records** across 1.55 million healthcare providers over 6 years (2018-2023) to detect fraudulent billing patterns, identify organized fraud rings, and estimate the financial damage caused by confirmed fraud.

### Key Results

| Component | Method | Result |
|---|---|---|
| Anomaly Detection | Ensemble (XGBoost + Z-Score + IF) | AUROC 0.88, P@100 = 26% (temporal eval) |
| Fraud Ring Detection | Leiden community detection on refined graph | 100% precision in top-50 communities |
| Graph Neural Network | GraphSAGE on 6.7M-node multi-year graph | AUROC 0.87 (temporal), AUPRC 0.56 (random split) |
| Causal Impact | Difference-in-Differences with CEM matching | $117.5M total excess across 362 matched providers |

### Key Findings

1. **Evaluation integrity matters more than model choice.** Random splitting inflates AUPRC by ~100x compared to temporal evaluation. Every fraud detection paper using random splits on temporal data is overstating results.

2. **Leaked features improve metrics but hurt the model.** Removing neighbor-fraud-rate (a label proxy with 648x test-set separation) improved AUPRC by 42%. The model learned actual graph structure instead of shortcuts.

3. **Graph refinement matters more than architecture.** Reducing from 61M to 17.5M edges (removing noisy similarity and geographic edges) tripled GNN performance. Edge engineering > model selection.

4. **GNNs complement tabular models, they don't replace them.** Under honest temporal evaluation, GraphSAGE matches XGBoost. The graph's real value is community-level fraud ring discovery (100% precision), not individual classification.

5. **Medicare fraud ≠ excess billing.** Causal analysis showed most fraud types (kickbacks, controlled substances) don't manifest as billing volume anomalies. Only 43% of confirmed fraud providers bill more than matched peers.

## Architecture
```
┌─────────────────────────────────────────────────────┐
│                    MedGuard Pipeline                 │
├──────────┬──────────┬──────────────┬────────────────┤
│ NB01     │ NB02     │ NB03         │ NB04           │
│ Data     │ Feature  │ Anomaly      │ Graph Network  │
│ Acquisi- │ Engine-  │ Detection &  │ Analysis &     │
│ tion &   │ ering    │ Ensemble     │ GNN Experiments│
│ EDA      │          │              │                │
├──────────┴──────────┴──────────────┼────────────────┤
│ NB05                               │ NB06           │
│ Causal Impact Estimation           │ Dashboard &    │
│ (DiD + Matching)                   │ Investigation  │
│                                    │ Briefs         │
└────────────────────────────────────┴────────────────┘
```

## Data Sources

All publicly available CMS data. No private health records or patient information.

| Dataset | Records | Years |
|---|---|---|
| Medicare Physician & Other Practitioners PUF | 58M+ rows | 2018-2023 |
| Medicare Part D Prescribers | 77M+ rows | 2021-2023 |
| NPPES NPI Registry | 1.55M providers | 2026 snapshot |
| LEIE Exclusion List | 82,714 records | Cumulative |
| HCPCS Code Reference | 58M+ procedure-level rows | 2018-2023 |

## Graph Construction

The provider network graph was constructed on ASU's Sol supercomputer with three-phase refinement:

**Phase 1: Multi-year graph** — 6.7M provider-year nodes, 7 edge types (shared address, organization, temporal self-links, billing similarity, shared rare HCPCS codes, geographic proximity, risk-amplified connections).

**Phase 2: Edge refinement** — Neighbor inconsistency filtering (downweight risk-dissimilar connections) + safe label-aware edge boosting (train-only, fraud-fraud amplification) + PPR diffusion from fraud seeds.

**Phase 3: Noise removal** — Geographic and PPR edges converted to node features, similarity threshold raised from 0.85 to 0.95. Final: 17.5M high-signal edges (72% reduction from 61.5M).

## Feature Engineering

20 peer-relative z-score features across 4 families:

- **Billing intensity:** services per beneficiary, payment ratios, charge-to-payment ratio
- **E&M upcoding:** level-5 to level-3 visit ratio, upcoding rate
- **Prescription patterns:** opioid rate, brand-name ratio, cost per claim
- **Shell provider signals:** NPI age, address co-location count, reactivation flags

All features normalized within specialty-state peer groups (3,950 groups, median size 383).

## Notebooks

| Notebook | Description | Compute |
|---|---|---|
| `01_data_acquisition_and_eda.ipynb` | Data loading, label engineering, EDA | Local (32GB RAM) |
| `02_feature_engineering.ipynb` | 20 features, peer groups, z-scores | Local |
| `03_anomaly_detection.ipynb` | Ensemble model, glass-box explainer | Local |
| `04A_graph_reconstruction_sol.ipynb` | Multi-year graph, 7 edge types, community detection | ASU Sol (256GB, A100) |
| `04A_v3_graph_refinement.ipynb` | Three-phase edge refinement | ASU Sol |
| `04B_gnn_experiments.ipynb` | Architecture comparison, leakage audit, temporal validation | ASU Sol |
| `05_causal_impact.ipynb` | Provider matching, DiD, fraud type breakdown | Local |
| `06_dashboard.ipynb` | Streamlit app data preparation | Local |

## Dashboard

Interactive Streamlit dashboard for SIU investigators:
- **Executive Overview:** Risk distribution, state/specialty heatmaps
- **Provider Lookup:** NPI search with radar chart and investigation flags
- **Top Flagged Providers:** Sortable, filterable priority list
- **Fraud Ring Communities:** Community drill-down with member details
- **Investigation Brief Generator:** Downloadable per-provider summaries

Run with:
```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

## Technical Stack

| Component | Tools |
|---|---|
| Data Processing | pandas, NumPy, pyarrow, parquet |
| ML — Supervised | XGBoost, scikit-learn |
| ML — Unsupervised | Isolation Forest |
| Graph Analysis | NetworkX, igraph, leidenalg |
| Graph ML | PyTorch Geometric (GCN, GraphSAGE, GAT) |
| Causal Inference | scipy, CEM matching |
| Visualization | matplotlib, seaborn, Plotly |
| Dashboard | Streamlit |
| HPC | ASU Sol (SLURM, A100 GPU, 256GB RAM) |

## Compute

- **Local:** Windows, 32GB RAM, RTX 4070 (8GB VRAM) — Notebooks 01-03, 05-06
- **ASU Sol Supercomputer:** 256GB RAM, 16 cores, NVIDIA A100 80GB — Notebook 04 (graph construction + GNN experiments)

## Honest Limitations

- **Temporal degradation:** All models show ~100x AUPRC drop under temporal evaluation vs random split. Fraud patterns evolve faster than historical labels can capture.
- **Label sparsity:** Only 1,172 of 82,714 LEIE records match to billing data (28.2%). Most excluded entities are pharmacies and DME suppliers outside the Physician PUF.
- **No patient-level data:** CMS public data doesn't include beneficiary identifiers. Patient-sharing edges (the strongest fraud ring signal) cannot be constructed.
- **Survivorship bias:** 994 fraud labels in 2018 → 116 in 2023. The most aggressive fraudsters are caught first, making detection progressively harder.
- **Causal results not significant:** p=0.29 overall. Excess billing is driven by 10 outlier providers. Most fraud types don't manifest as billing volume anomalies.

## Author

**Vineeth Krishna S K**
- GitHub: [vineek28](https://github.com/vineek28)
- Research Assistant, Arizona State University

## Acknowledgments

Compute resources provided by ASU Research Computing's [Sol supercomputer](https://links.asu.edu/sol-top500).
