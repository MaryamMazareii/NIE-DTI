"""Neighbourhood-label agreement, aligned by entity ID rather than row order.

The serialized ChemBERTa/ESM features are pandas DataFrames indexed by
DrugBank / UniProt / KEGG id, so every metric and every label set is joined on
that index.  This removes the ordering assumption in the first pass.

Question: for each entity, do its k nearest neighbours under a given metric
share at least one interaction partner?  A metric whose neighbours share
partners is informative for DTI; the random floor says what chance alone gives.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "DCGAT-DTI" / "data"
sys.path.insert(0, str(HERE))
from common.compat import install_numpy2_unpickle_shim  # noqa: E402

install_numpy2_unpickle_shim()

RNG = np.random.default_rng(0)
KS = (5, 10, 20)


def read_csv(p):
    with open(p, newline="", encoding="utf8") as fh:
        return list(csv.DictReader(fh))


def load_df(name):
    return torch.load(DATA / "serialized" / name, map_location="cpu",
                      weights_only=False)


def tanimoto(fp):
    b = (fp > 0).astype(np.float32)
    inter = b @ b.T
    pop = b.sum(1)
    return inter / np.maximum(pop[:, None] + pop[None, :] - inter, 1e-12)


def order_from_sim(s):
    s = np.asarray(s, dtype=np.float32).copy()
    np.fill_diagonal(s, -np.inf)
    return np.argsort(-s, axis=1)


def order_from_emb(x, cosine=False):
    t = torch.tensor(np.asarray(x), dtype=torch.float32)
    if cosine:
        t = t / (t.norm(dim=1, keepdim=True) + 1e-12)
        return order_from_sim((t @ t.T).numpy())
    return order_from_sim(-torch.cdist(t, t).numpy())


def agree(order, k, sets):
    hits = tot = 0
    for i in range(order.shape[0]):
        if not sets[i]:
            continue
        for j in order[i, :k]:
            tot += 1
            if sets[i] & sets[j]:
                hits += 1
    return hits / max(tot, 1)


def rand_agree(n, k, sets):
    hits = tot = 0
    for i in range(n):
        if not sets[i]:
            continue
        c = RNG.choice(n - 1, size=k, replace=False)
        for j in c + (c >= i):
            tot += 1
            if sets[i] & sets[j]:
                hits += 1
    return hits / max(tot, 1)


def isolation(x, thr):
    t = torch.tensor(np.asarray(x), dtype=torch.float32)
    d = torch.cdist(t, t).numpy()
    np.fill_diagonal(d, np.inf)
    deg = (d < thr).sum(1)
    return float((deg == 0).mean()), float(deg.mean())


def report(title, n, sets, entries, note=""):
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)
    if note:
        print("   " + note)
    cov = sum(1 for s in sets if s)
    print(f"   entities {n}, with >=1 known partner {cov}")
    print(f"   {'metric':<26}" + "".join(f"   k={k:<7}" for k in KS))
    base = [rand_agree(n, k, sets) for k in KS]
    print(f"   {'random (floor)':<26}" + "".join(f"  {v:7.2%} " for v in base))
    for label, order in entries:
        vals = [agree(order, k, sets) for k in KS]
        lift = [v / max(b, 1e-9) for v, b in zip(vals, base)]
        print(f"   {label:<26}" + "".join(f"  {v:7.2%} " for v in vals)
              + "  lift " + " ".join(f"{x:4.1f}x" for x in lift))


def pairs_luo():
    import pickle
    with open(HERE.parent / "cache" / "luo__random_balanced_fold1.pkl", "rb") as fh:
        d = pickle.load(fh)
    out = []
    for f in d["DTI"].values():
        for dr, pr, lab in zip(f["Drug_ID"], f["Prot_ID"], f["label"]):
            if float(lab) > 0:
                out.append((str(dr), str(pr)))
    return out


def pairs_yamanishi():
    rows = read_csv(DATA / "yamanishi_08" / "data_folds" /
                    "warm_start_1_1" / "train_fold_1.csv")
    return [(r["head"], r["tail"]) for r in rows if float(r["label"]) > 0]


def build_sets(ids, pairs, drug_side):
    idx = {d: i for i, d in enumerate(ids)}
    sets = [set() for _ in ids]
    miss = 0
    for dr, pr in pairs:
        key, val = (dr, pr) if drug_side else (pr, dr)
        i = idx.get(key)
        if i is None:
            miss += 1
            continue
        sets[i].add(val)
    return sets, miss


def run(dataset):
    if dataset == "luo":
        pairs = pairs_luo()
        drug_df = load_df("luo_PubChem10M.pt")
        prot_df = load_df("luo_ESM.pt")
        smiles = read_csv(DATA / "luo's_dataset" / "feature" / "drug_smiles.csv")
        fp_all = np.loadtxt(DATA / "luo's_dataset" / "feature" / "morganfp.txt",
                            delimiter=",")
        fp_ids = [r["id"] for r in smiles]
    else:
        pairs = pairs_yamanishi()
        drug_df = load_df("yamanishi_PubChem10M.pt")
        prot_df = load_df("yamanishi_ESM.pt")
        struc = read_csv(DATA / "yamanishi_08" / "791drug_struc.csv")
        fp_all = np.loadtxt(DATA / "yamanishi_08" / "morganfp.txt", delimiter=",")
        fp_ids = [r["drug_id"] for r in struc]

    # ---- drugs: restrict to ids present in BOTH the embeddings and the fps
    fp_pos = {d: i for i, d in enumerate(fp_ids)}
    emb_ids = [str(i) for i in drug_df.index]
    keep = [d for d in emb_ids if d in fp_pos]
    demb = drug_df.loc[[d for d in keep]].to_numpy(dtype=np.float32)
    dfp = fp_all[[fp_pos[d] for d in keep]]
    dsets, dmiss = build_sets(keep, pairs, drug_side=True)
    iso, deg = isolation(demb, 5.0)
    report(f"DRUG metrics - {dataset}", len(keep), dsets, [
        ("ChemBERTa L2 (DCGAT)", order_from_emb(demb)),
        ("ChemBERTa cosine", order_from_emb(demb, cosine=True)),
        ("Morgan Tanimoto", order_from_sim(tanimoto(dfp))),
    ], note=(f"id-matched drugs {len(keep)}/{len(emb_ids)}, "
             f"unmatched pairs {dmiss} | DCGAT thr=5.0 -> isolated {iso:.1%}, "
             f"mean degree {deg:.1f}"))

    # ---- proteins
    pids = [str(i) for i in prot_df.index]
    pemb = prot_df.to_numpy(dtype=np.float32)
    psets, pmiss = build_sets(pids, pairs, drug_side=False)
    iso2, deg2 = isolation(pemb, 2.0)
    report(f"PROTEIN metrics - {dataset}", len(pids), psets, [
        ("ESM-2 L2 (DCGAT)", order_from_emb(pemb)),
        ("ESM-2 cosine", order_from_emb(pemb, cosine=True)),
    ], note=(f"proteins {len(pids)}, unmatched pairs {pmiss} | "
             f"DCGAT thr=2.0 -> isolated {iso2:.1%}, mean degree {deg2:.1f}"))


if __name__ == "__main__":
    for ds in ("luo", "yamanishi"):
        run(ds)
