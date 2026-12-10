"""Capstone starter: load one of the supplied datasets and print what the first hour needs.

    uv run python capstone/starter.py wadi_renewals        # from labs/

It builds nothing for you. It shows the table, the entity and time structure, the missing values and the
decision with its costs, so that you can write the framing before any model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 201


def load(key: str) -> tuple[pd.DataFrame, dict]:
    info = json.loads((HERE / "datasets.json").read_text(encoding="utf-8"))[key]
    return pd.read_csv(HERE / info["file"], parse_dates=[info["time"]]), info


def main() -> None:
    key = sys.argv[1] if len(sys.argv) > 1 else "wadi_renewals"
    df, info = load(key)
    print(info["organisation"]); print("Question:", info["question"]); print("Decision:", info["decision"])
    print(f"\n{len(df):,} rows, {df[info['entity']].nunique():,} values of {info['entity']}, "
          f"from {df[info['time']].min():%d %b %Y} to {df[info['time']].max():%d %b %Y}")
    print(f"target `{info['target']}`: rate {df[info['target']].mean():.1%}")
    print("\ncolumns:"); print(df.dtypes.to_string())
    missing = df.isna().mean()
    print("\nmissing shares:"); print(missing[missing > 0].round(3).to_string())
    print("\nrows per entity:"); print(df[info["entity"]].value_counts().describe().round(1).to_string())
    print("\nNext: write the target, the unit and the moment. Which columns exist at that moment? Which do not?")


if __name__ == "__main__":
    main()
