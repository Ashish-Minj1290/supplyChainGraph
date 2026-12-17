# Final-year project report outline

Suggested structure for the B.Tech report on **SupplyGraph Intelligence: A Graph Neural Network-Based Supply
Chain Disruption Prediction and Risk Intelligence Platform**. Page counts are a guide for a 60-80 page report.
Sources for each section are given in brackets; every result must be copied from the generated reports, not
retyped from memory.

## Front matter
Title page, certificate, declaration, acknowledgement, **abstract** (250-300 words: problem, approach, data,
honest headline result, system), table of contents, lists of figures, tables and abbreviations.

**Abstract must say:** synthetic data; heterogeneous GNN and temporal GNN compared against LR/XGBoost on the same
chronological test set; all learned models about 1.3-1.5x random PR-AUC with overlapping confidence intervals;
deterministic simulation for downstream impact; FastAPI + React platform.

## 1. Introduction (5-6 pages)
1.1 Supply-chain disruptions and why multi-tier visibility matters
1.2 Why graphs: suppliers, factories and customers are connected; risk propagates
1.3 Problem statement: predict *who* may be disrupted (probability) and *what happens* if they are (impact)
1.4 Objectives (from the project brief: modules A-K)
1.5 Scope and constraints: real GNNs, no LLMs or external AI APIs, synthetic data, local deployment
1.6 Contributions (pipeline, leakage-tested evaluation, simulation engine, platform)
1.7 Report organisation

## 2. Literature review (8-10 pages)
2.1 Supply-chain risk management and disruption types
2.2 Classical prediction: logistic regression, gradient boosting (XGBoost)
2.3 Graph neural networks: GCN, GraphSAGE, GAT
2.4 Heterogeneous GNNs: R-GCN, HAN, **HGT** (Hu et al., WWW 2020)
2.5 Temporal / dynamic GNNs: snapshot-based (GNN + RNN), EvolveGCN, TGN; GRU vs LSTM
2.6 GNNs for supply chains and knowledge graphs in logistics
2.7 Evaluation under class imbalance: PR-AUC vs ROC-AUC; temporal leakage and purged splits
2.8 Research gap and how this project addresses it
(Cite primary papers; do not cite results you have not read.)

## 3. Requirements and system design (6-8 pages) [architecture.md]
3.1 Functional requirements (prediction, analytics, simulation, inventory risk, API, dashboard)
3.2 Non-functional requirements (reproducibility, no leakage, testability, modularity)
3.3 Architecture diagram (offline pipeline vs serving stack)
3.4 Module design (table of modules and responsibilities)
3.5 Data flow and artifact formats
3.6 Database design (simulation_runs table)
3.7 Technology choices and justification

## 4. Synthetic dataset (6-8 pages) [dataset.md, reports/eda_summary.json, figures]
4.1 Why synthetic data
4.2 Network generation (tiers, regions, alternatives)
4.3 Weekly simulation (demand, capacity, inventory, deliveries)
4.4 Disruption model (hazard equation, hidden causes, precursors)
4.5 Label definition and missing labels at the end
4.6 Data dictionary and validation (34 checks), reproducibility (byte-identical regeneration)
4.7 Exploratory statistics (event causes, label rate, feature differences by label)

## 5. Methodology (12-15 pages) [methodology.md]
5.1 Graph construction: `HeteroData`, node and edge features, reverse edges, id mapping, scaling
5.2 Graph analytics: exposure, single points of failure
5.3 Chronological split with purge gaps; leakage controls and the tests that prove them
5.4 Baselines: LR, XGBoost, feature sets, imbalance handling
5.5 HGT: equations of heterogeneous attention, architecture, training, early stopping
5.6 Temporal HGT + GRU: windowing, joint training, multi-horizon head, ablation design
5.7 Evaluation protocol: PR-AUC, thresholds, bootstrap, seeds, paired comparison
5.8 Disruption simulation: flow model, scenarios, inventory metrics, alternative scoring

## 6. Implementation (6-8 pages)
6.1 Project structure and tooling (uv, PyTorch CPU, PyG, FastAPI, React, Docker)
6.2 Key code: `graph.build`, `HGTClassifier`, `TemporalHGT`, `simulation.simulate`
6.3 API design and validation [api.md]
6.4 Dashboard pages with screenshots [docs/screenshots]
6.5 Separation of training and inference

## 7. Results and discussion (10-12 pages) [results.md, reports/*.md]
7.1 Data and split statistics
7.2 Baselines vs HGT: tables, PR curves, confusion matrices
7.3 Temporal model by horizon; ablations; paired comparison
7.4 Discussion: why the GNN does not clearly win here (hidden causes, weak contagion, small test set)
7.5 Simulation case study: SUP_0028
7.6 Testing and audit results (94 tests, 39 audit checks, 28 end-to-end checks)

## 8. Testing and validation (3-4 pages)
Unit, integration, end-to-end, leakage tests, data and graph validators, audit; what is not tested.

## 9. Limitations and future work (3-4 pages) [limitations.md, note.md]
Real data, stronger-signal and multi-seed experiments, rolling validation, calibration, GNN explainability,
dynamic networks, stochastic simulation, authentication and deployment.

## 10. Conclusion (1-2 pages)

## References
IEEE style. Minimum: HGT (Hu et al. 2020), R-GCN (Schlichtkrull et al. 2018), HAN (Wang et al. 2019), GCN (Kipf &
Welling 2017), GAT (Veličković et al. 2018), GRU (Cho et al. 2014), PyTorch Geometric (Fey & Lenssen 2019),
XGBoost (Chen & Guestrin 2016), PR vs ROC (Saito & Rehmsmeier 2015; Davis & Goadrich 2006), purged
cross-validation (López de Prado 2018), plus supply-chain risk surveys you have actually read.

## Appendices
A. Data dictionary  B. Configuration file  C. API reference  D. Full result tables  E. Test list
F. Installation guide  G. Screenshots
