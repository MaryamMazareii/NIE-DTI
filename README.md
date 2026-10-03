# NIE-DTI
Neighborhood-Informed Evidence Graph Attention Network for Cold-Start Drug-Target Interaction Prediction


Neighbourhood-centred graph attention for cold-start drug–target interaction (DTI) prediction, with a controlled evaluation protocol that audits the benchmarks it runs on.

This repository extends **DCGAT-DTI** (Abir et al., 2026) — a cross-graph attention model over drug and protein similarity graphs — and adds a precomputed, fold-safe neighbourhood pipeline, a corrected cross-modal selection mechanism, explicit neighbour-interaction features, and a hardness-reweighted contrastive loss. Every run also records a measured audit of its own split (does it actually hold out an unseen entity?) and scores predictions at both the natural class prior and a resampled 1:1 prior, because the two are not comparable.

## What changes relative to DCGAT-DTI

| Component | DCGAT-DTI (baseline) | NIE-GAT (this work) |
|---|---|---|
| Similarity graph | rebuilt inside each minibatch | precomputed once per fold, over training entities only |
| Edge rule | fixed distance threshold | *k*-nearest, gated by a learned radius |
| Drug graph metric | ChemBERTa Euclidean distance | Morgan-fingerprint Tanimoto distance |
| Neighbour ranking | raw distance | CSLS local scaling (hubness correction) |
| Cross-modal selection | computed, then replaced by an all-ones mask | top-*k*, applied before softmax (not after) |
| Neighbours' known interactions | unused | two explicit scalar features (§2.7 of the manuscript) |
| Contrastive loss | none / uniform negatives | negatives reweighted by hardness |

Drug and protein node features remain frozen, pretrained embeddings (ChemBERTa 768-d, ESM-2 1280-d) throughout — nothing here fine-tunes an encoder. The fingerprint is used only to define the drug-side neighbourhood metric, never as a node feature.

## Pipeline

```
prepare_data.py   → builds/caches per-dataset features, folds, and fingerprints
train.py          → trains one (dataset, split, balance, variant, seed/fold) cell
tune.py           → validation-only hyperparameter sweep (never touches test data)
aggregate.py      → combines per-run result records into tables/*.csv
figures.py        → regenerates the figure set from aggregated tables
report.py         → renders tables/report*.md from the aggregated CSVs
verify_rerun.py   → re-derives metrics directly from per-run records as a cross-check
```

Each `train.py` run writes a self-contained result record (config, measured split audit, test-set fingerprint, learned radius, cross-selection sparsity, validation threshold, parameter/memory counts). `aggregate.py` refuses to build a table from runs that mix validation protocols or that share an identical test-set fingerprint — the second guard exists because an earlier fold-selection defect caused ten nominal folds to silently evaluate the same fold ten times (see Manuscript §3.2).

Example:

```bash
python train.py --dataset yamanishi --split cold_drug --balance unbalanced --variant full --fold 1
python aggregate.py --protocol full
python figures.py
```

## Datasets

| Dataset | Drugs | Targets | Replication unit | Split source |
|---|---|---|---|---|
| BindingDB | 9,386 | 903 | 5 seeds | constructed at run time |
| DrugBank | 1,603 | 2,203 | 5 seeds | constructed at run time |
| Yamanishi_08 | 791 | 722 | 10 folds | distributed fold files |
| Luo | 708 | 1,129 | 10 folds | distributed fold files |

**Measured, not assumed:** of the four distributed cold-start fold directories for Yamanishi_08 and Luo, only Yamanishi_08's drug-cold folds actually withhold an unseen entity on every fold. The other three (Yamanishi_08 protein-cold, Luo drug-cold, Luo protein-cold) hold out no unseen entity on any fold and are reported in this work as warm-start, regardless of their directory name. This is why every run computes and stores its own unseen-entity fraction rather than trusting the split's label.

## Evaluation protocol

- **Two scoring priors per run:** the natural test-set prior, and a 1:1 resampled prior (20 resamples, averaged). AUPRC is prior-dependent; AUROC is not. The two are never compared to each other.
- **Threshold selection** for F1/precision/recall/MCC is always made on the validation split, never on test (`threshold_source = "validation"` is logged and verified for every run).
- **Comparisons are paired against an in-house reproduction** of DCGAT-DTI, run through the identical pipeline, splits, and evaluation code — not against the baseline's published numbers — so no difference can be attributed to a pipeline discrepancy.
- Paired *t*-test and Wilcoxon signed-rank test are both reported over matched replicates (5 seeds or 10 folds); no multiplicity correction is applied, and results are read for effect size and directional consistency rather than binary significance.

## Results, in brief

- The **default configuration** is statistically indistinguishable from the baseline reproduction on every one of the nine cold-start cells whose split integrity is confirmed (ΔAUPRC −0.014 to +0.030; no cell reaches *p* < 0.05).
- A **validation-tuned configuration** (4 hyperparameters, selected on validation AUPRC only) gains modestly on Yamanishi_08 cold-drug and DrugBank cold-drug, and regresses reliably on BindingDB cold-drug — none of this survives multiplicity correction.
- In the **component ablation**, only cross-neighbourhood selection (−0.020 AUPRC when removed) and the neighbour-interaction profiles (−0.012) exceed an empirical noise floor of 0.010 AUPRC. The contrastive objective and the hubness correction show no measurable effect.
- The in-house baseline reproduction matches DCGAT-DTI's published values on 5 of 9 comparable cells and falls short by 0.09–0.17 AUPRC on 3.


## Environment

- Python, PyTorch 2.11+cu128 (Blackwell/sm_120 GPUs need the cu128 wheel specifically), PyTorch Geometric (core modules only — no `torch-scatter`/`torch-sparse`), PyTorch Lightning, RDKit, Biopython.
- See `requirements.txt` for the full list and known version traps (numpy ≥2 required, pandas <3 required).
- All reported runs used a single NVIDIA RTX 5070 in single precision; total training time across the full experiment grid (880 runs) was ~166 GPU-hours.
