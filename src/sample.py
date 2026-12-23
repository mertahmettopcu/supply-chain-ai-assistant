"""Optional rebuild from the pinned upstream ZIP."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip"
SHA = "cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774"


def extract(archive, folder):
    """sales.csv is the two years the app answers about; history.csv and calendar.csv feed the forecast."""
    if sha256(Path(archive).read_bytes()).hexdigest() != SHA:
        raise ValueError("Source ZIP changed. Verify provenance before rebuilding.")
    days = [f"d_{d}" for d in range(1, 1942)]
    with ZipFile(archive) as z:
        calendar = pd.read_csv(z.open("calendar.csv"))
        raw = pd.read_csv(z.open("sales_train_evaluation.csv"),
                          usecols=["store_id", "cat_id", *days])
    sub = raw[raw.store_id.isin(["CA_1", "TX_1", "WI_1"])]
    totals = sub.groupby(["store_id", "cat_id"])[days].sum()
    data = totals.T.set_axis(calendar.date.iloc[:1941]).stack(["store_id", "cat_id"])
    data = data.rename("units").reset_index().set_axis(["day", "store", "category", "units"], axis=1)
    data.to_csv(folder / "history.csv", index=False)
    data[data.day >= calendar.date.iloc[1213]].to_csv(folder / "sales.csv", index=False)
    calendar[["date", "snap_CA", "snap_TX", "snap_WI", "event_name_1"]].to_csv(folder / "calendar.csv", index=False)


def load_history():
    """Every day since January 2011. The last two years are exactly sales.csv."""
    df = pd.read_csv(ROOT / "data/history.csv", parse_dates=["day"])
    df = df.sort_values(["day", "store", "category"]).reset_index(drop=True)
    recent = load()
    tail = df[df.day >= recent.day.min()].reset_index(drop=True)
    pd.testing.assert_frame_equal(tail, recent)
    return df


def load():
    df = pd.read_csv(ROOT / "data/sales.csv", parse_dates=["day"])
    assert not df.duplicated(["day", "store", "category"]).any()
    assert df.units.ge(0).all() and df.day.nunique() == 728
    assert len(df) == 728 * 9 and df.groupby(["store", "category"]).size().eq(728).all()
    assert (df.day.max() - df.day.min()).days == 727
    return df.sort_values(["day", "store", "category"]).reset_index(drop=True)
