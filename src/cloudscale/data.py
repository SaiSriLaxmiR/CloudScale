from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests


DATA_URL = (
    "https://raw.githubusercontent.com/numenta/NAB/master/"
    "data/realAWSCloudwatch/elb_request_count_8c0756.csv"
)


def load_workload(
    path: str | Path = "data/raw/elb_request_count_8c0756.csv",
    download: bool = True,
) -> pd.DataFrame:
    """Load the public NAB AWS ELB request-count trace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        response = requests.get(DATA_URL, timeout=30)
        response.raise_for_status()
        path.write_bytes(response.content)

    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.rename(columns={"value": "requests"})
    frame["requests"] = pd.to_numeric(frame["requests"], errors="coerce")

    return (
        frame.dropna(subset=["timestamp", "requests"])
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )
