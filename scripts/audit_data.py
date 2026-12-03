from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/raw/molecular-odor-dataset"
OUTPUT_DIR = ROOT / "reports/dataset_audit"

SPLITS = ["train", "val", "test"]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    labels = (
        pd.read_csv(DATA_DIR / "labels.csv", header=None)
        .iloc[:, 0]
        .astype(str)
        .str.strip()
        .tolist()
    )

    if len(labels) != 50 or len(set(labels)) != 50:
        raise ValueError(f"Expected 50 Unique labels, found {len(labels)}")

    summaries = {}
    molecule_records = []
    distribution_records = []

    for split in SPLITS:
        df = pd.read_csv(DATA_DIR / f"{split}.csv")

        expected_columns = ["smiles", *labels]
        if list(df.columns) != expected_columns:
            raise ValueError(f"Unexpected schema in {split}.csv")

        smiles = df["smiles"]
        label_data = df[labels].apply(pd.to_numeric, errors="coerce")

        missing_smiles = smiles.isna() | smiles.astype(str).str.strip().eq("")

        missing_labels = int(label_data.isna().sum().sum())
        non_binary = label_data.notna() & ~label_data.isin([0, 1])

        positive_counts = label_data.eq(1).sum()

        for label in labels:
            distribution_records.append(
                {
                    "split": split,
                    "label": label,
                    "positive_count": int(positive_counts[label]),
                    "prevalence": float(positive_counts[label] / len(df)),
                }
            )

        valid_rows = label_data.notna().all(axis=1) & (
            label_data.isin([0, 1]).all(axis=1)
        )

        cardinality = label_data.eq(1).sum(axis=1)

        invalid_smiles_count = 0

        for index, value in smiles.items():
            mol = None

            if not pd.isna(value) and str(value).strip():
                mol = Chem.MolFromSmiles(str(value))

            if mol is None:
                invalid_smiles_count += 1
                canonical = None
                scaffold = None
            else:
                canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

                scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
                scaffold = (
                    Chem.MolToSmiles(scaffold_mol, canonical=True)
                    if scaffold_mol.GetNumAtoms()
                    else ""
                )

            molecule_records.append(
                {
                    "split": split,
                    "row_index": index,
                    "smiles": value,
                    "canonical_smiles": canonical,
                    "scaffold": scaffold,
                }
            )

        summaries[split] = {
            "rows": len(df),
            "columns": len(df.columns),
            "missing_smiles": int(missing_smiles.sum()),
            "invalid_smiles": invalid_smiles_count,
            "exact_duplicate_smiles": int(smiles.dropna().duplicated(keep=False).sum()),
            "missing_label_cells": missing_labels,
            "non_binary_label_cells": int(non_binary.sum().sum()),
            "rows_with_no_labels": int((cardinality[valid_rows] == 0).sum()),
            "mean_labels_per_molecule": float(cardinality[valid_rows].mean()),
        }

    # Examine canonical molecular duplicates across splits.
    molecules = pd.DataFrame(molecule_records)
    valid_molecules = molecules.dropna(subset=["canonical_smiles"])

    canonical_groups = valid_molecules.groupby("canonical_smiles").agg(
        splits=("split", lambda x: ",".join(sorted(set(x)))),
        split_count=("split", "nunique"),
        row_count=("split", "size"),
    )

    cross_split_duplicates = canonical_groups[
        canonical_groups["split_count"] > 1
    ].reset_index()

    # Examine shared Bemis-Murcko scaffolds.
    scaffold_groups = (
        valid_molecules[valid_molecules["scaffold"] != ""]
        .groupby("scaffold")
        .agg(
            splits=("split", lambda x: ",".join(sorted(set(x)))),
            split_count=("split", "nunique"),
            molecule_count=("canonical_smiles", "nunique"),
        )
    )

    shared_scaffolds = scaffold_groups[scaffold_groups["split_count"] > 1].reset_index()

    pd.DataFrame(distribution_records).to_csv(
        OUTPUT_DIR / "label_distribution.csv", index=False
    )
    molecules.to_csv(OUTPUT_DIR / "molecule_audit.csv", index=False)
    cross_split_duplicates.to_csv(
        OUTPUT_DIR / "cross_split_duplicates.csv", index=False
    )
    shared_scaffolds.to_csv(OUTPUT_DIR / "shared_scaffolds.csv", index=False)

    report = {
        "label_count": len(labels),
        "labels": labels,
        "splits": summaries,
        "cross_split_canonical_duplicates": len(cross_split_duplicates),
        "shared_nonempty_scaffolds": len(shared_scaffolds),
    }

    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"\nAudit reports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
