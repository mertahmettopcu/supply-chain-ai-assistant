"""Optional rebuild from the pinned upstream ZIP."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip"
SHA = "cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774"


def extract(archive, target):
    if sha256(Path(archive).read_bytes()).hexdigest() != SHA:
        raise ValueError("Source ZIP changed. Verify provenance before rebuilding.")
    days = [f"d_{d}" for d in range(1214, 1942)]
    with ZipFile(archive) as z:
        calendar = pd.read_csv(z.open("calendar.csv"))
        raw = pd.read_csv(z.open("sales_train_evaluation.csv"),
                          usecols=["store_id", "cat_id", *days])
    sub = raw[raw.store_id.isin(["CA_1", "TX_1", "WI_1"])]
    totals = sub.groupby(["store_id", "cat_id"])[days].sum()
    data = totals.T.set_axis(calendar.date.iloc[1213:1941]).stack(["store_id", "cat_id"])
    data.rename("units").reset_index().set_axis(
        ["day", "store", "category", "units"], axis=1).to_csv(target, index=False)


def load():
    df = pd.read_csv(ROOT / "data/sales.csv", parse_dates=["day"])
    assert not df.duplicated(["day", "store", "category"]).any()
    assert df.units.ge(0).all() and df.day.nunique() == 728
    assert len(df) == 728 * 9 and df.groupby(["store", "category"]).size().eq(728).all()
    assert (df.day.max() - df.day.min()).days == 727
    return df.sort_values(["day", "store", "category"]).reset_index(drop=True)
