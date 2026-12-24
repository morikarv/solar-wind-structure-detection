"""Small, self-contained Wind interval for offline demonstrations."""

from datetime import UTC, date, datetime, time, timedelta
from io import BytesIO

import numpy as np
import pandas as pd

from .inference import ASSETS, CHANNELS, ROOT

FIRST = date(2016, 3, 6)
LAST = FIRST + timedelta(days=6)
FILE = ASSETS / "wind_week.npz"
SOURCE = "Wind-demo"


def _minutes():
    start = datetime.combine(FIRST, time.min, UTC) - timedelta(hours=5)
    end = datetime.combine(LAST + timedelta(days=1), time.min, UTC)
    return pd.date_range(start, end, freq="min", inclusive="left")


def load_week(start, end):
    with np.load(FILE, allow_pickle=False) as data:
        frame = pd.DataFrame(data["samples"], index=_minutes(), columns=CHANNELS)
        events = [
            {"time": datetime.fromisoformat(t), "label": label, "catalog": catalog}
            for t, label, catalog in data["events"]
            if start <= datetime.fromisoformat(t) <= end
        ]
    return frame.loc[start - timedelta(hours=5) : end], events


def export():
    """Only needed to rebuild the fixture from the local research archive."""
    raw = ROOT / "models/iter3/data/raw/wind_continuous_v3/test/chunks"
    grid = _minutes()
    parts = []
    for path in sorted(raw.glob("*.parquet")):
        first = datetime.strptime(path.stem, "%Y%m%dT%H%M").replace(tzinfo=UTC)
        if first > grid[-1] or first + timedelta(days=7) <= grid[0]:
            continue
        chunk = pd.read_parquet(BytesIO(path.read_bytes()), columns=["time", *CHANNELS])
        chunk["time"] = pd.to_datetime(chunk.time, utc=True)
        parts.append(chunk.set_index("time"))
    frame = pd.concat(parts, verify_integrity=True).sort_index().loc[grid, CHANNELS]
    metadata = pd.read_csv(ROOT / "data/processed/events_metadata.csv")
    events = []
    for row in metadata.itertuples():
        t = pd.Timestamp(row.event_time, tz="UTC")
        if FIRST <= t.date() <= LAST and row.coarse_label != "background":
            events.append((t.isoformat(), row.coarse_label, row.source))
    if not events:
        raise ValueError("Missing Wind catalogue labels")
    np.savez_compressed(
        FILE,
        samples=frame.to_numpy(dtype=np.float32),
        events=np.asarray(events, dtype=str),
    )
    print(FILE.name, FILE.stat().st_size, "bytes", frame.shape, events)


if __name__ == "__main__":
    export()
