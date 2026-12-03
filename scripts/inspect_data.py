from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/raw/molecular-odor-dataset"

FILES = ["train.csv", "val.csv", "test.csv", "labels.csv"]


def main() -> None:
    for filename in FILES:
        path = DATA_DIR / filename

        print(f"\n{'=' * 60}")
        print(f"\nFILE: {filename}")
        print(f"\n{'=' * 60}")

        df = pd.read_csv(path)

        # print(f"\nShape: {df.shape[0]}")
        print(f"\nColumns:\n {df.columns.tolist()}")
        # print(f"\nData types:\n {df.dtypes}")
        # print(f"\nMissing values:\n {df.isnull().sum()}")
        print(f"\nFirst 5 rows:\n {df.head().to_string()}")


if __name__ == "__main__":
    main()
