"""Module 5 - the drug-side metric space.

WHY THIS EXISTS.

DCGAT-DTI, DTI-LM and everything downstream of them use a single pretrained
embedding for two different jobs: as the *node feature* a GAT propagates, and
as the *metric* that decides who a node's neighbours are.  Those jobs have
different requirements, and measurement on this repo's own data shows the
second one is where the drug side fails.

Measured on the shipped features (see `diag_metric3.py`), asking how often a
drug's k nearest neighbours share at least one known target:

    dataset      k    ChemBERTa L2    Morgan-Tanimoto    random
    luo          5        34.8%            40.5%          4.1%
    luo         10        25.7%            30.5%          3.6%
    yamanishi    5        25.6%            39.9%          3.2%
    yamanishi   10        19.3%            30.1%          3.1%

ChemBERTa is not noise - it beats chance by 6-9x - but Tanimoto over Morgan
fingerprints is consistently better, by 16% relative on Luo and 56% on
Yamanishi.  The protein side shows no such gap: ESM-2 distances are already a
good metric (50.8% agreement at k=5 on Yamanishi), which is what one would
expect from a model trained on evolutionary data.  So the correction is
modality-specific, and this module supplies it for drugs only.

The node features do not change.  ChemBERTa stays the input to the GAT; only
the choice of *which* neighbours it aggregates over comes from here.

SOURCES, in order of preference:
  1. the Morgan fingerprints shipped with Luo and Yamanishi_08, which are the
     files DTI-LM's own pipeline produced;
  2. RDKit ECFP4 computed from the SMILES already in the preprocessing cache,
     for DrugBank and BindingDB;
  3. nothing - the caller falls back to the embedding metric and says so.

Never derived from interactions, so nothing here can leak a label.  The
`Similarity_Matrix_Drugs.txt` that Luo ships was checked against both
alternatives and tracks structure (r=0.63 vs Morgan-Tanimoto) far more than
interactions (r=0.19 vs target-set Jaccard), so it would also have been safe;
Morgan is used instead because it is available for every dataset.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

# (fingerprint file, id file, id column) relative to the DCGAT data root
_SHIPPED = {
    "luo": ("luo's_dataset/feature/morganfp.txt",
            "luo's_dataset/feature/drug_smiles.csv", "id"),
    "yamanishi": ("yamanishi_08/morganfp.txt",
                  "yamanishi_08/791drug_struc.csv", "drug_id"),
}


def _read_ids(path: Path, column: str) -> list[str]:
    with open(path, newline="", encoding="utf8") as fh:
        return [row[column] for row in csv.DictReader(fh)]


def _from_shipped(dataset: str, drug_ids, data_root: Path):
    spec = _SHIPPED.get(dataset)
    if spec is None:
        return None
    fp_rel, id_rel, id_col = spec
    fp_path, id_path = data_root / fp_rel, data_root / id_rel
    if not (fp_path.exists() and id_path.exists()):
        return None

    fp = np.loadtxt(fp_path, delimiter=",")
    ids = _read_ids(id_path, id_col)
    if len(ids) != fp.shape[0]:
        return None

    pos = {d: i for i, d in enumerate(ids)}
    rows, missing = [], 0
    for d in drug_ids:
        i = pos.get(str(d))
        if i is None:
            missing += 1
            rows.append(np.zeros(fp.shape[1]))
        else:
            rows.append(fp[i])
    if missing > 0.05 * len(drug_ids):        # too sparse to trust
        return None
    return np.vstack(rows), missing, f"shipped morganfp.txt ({fp.shape[1]} bit)"


def _from_rdkit(smiles_frame, drug_ids, n_bits=1024, radius=2):
    """ECFP4 from the SMILES already sitting in the preprocessing cache."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError:
        return None
    if smiles_frame is None:
        return None

    RDLogger.DisableLog("rdApp.*")
    col = next((c for c in smiles_frame.columns
                if str(c).upper() in ("SMILES", "SMILE")), None)
    if col is None:
        return None
    lookup = {str(i): s for i, s in zip(smiles_frame.index, smiles_frame[col])}

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    rows, missing = [], 0
    for d in drug_ids:
        smi = lookup.get(str(d))
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            missing += 1
            rows.append(np.zeros(n_bits))
            continue
        rows.append(np.asarray(gen.GetFingerprint(mol), dtype=np.float32))
    if missing > 0.05 * len(drug_ids):
        return None
    return np.vstack(rows), missing, f"RDKit ECFP{2 * radius} ({n_bits} bit)"


def load_drug_metric(dataset: str, drug_ids, data_root: Path,
                     smiles_frame=None, device="cpu"):
    """Binary fingerprint matrix aligned to `drug_ids`, or None.

    Returns (tensor (N, F), description) so the caller can log which source was
    used, or None when neither source is available - in which case the caller
    must fall back to the embedding metric and record that in the run JSON, so
    a result is never silently attributed to a metric it did not use.
    """
    for build in (lambda: _from_shipped(dataset, drug_ids, data_root),
                  lambda: _from_rdkit(smiles_frame, drug_ids)):
        got = build()
        if got is None:
            continue
        arr, missing, source = got
        t = torch.tensor((arr > 0).astype(np.float32), device=device)
        note = f"{source}, {t.shape[0]} drugs"
        if missing:
            note += f", {missing} without a fingerprint (zero vector)"
        return t, note
    return None
