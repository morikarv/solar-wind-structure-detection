"""Analyze complete trailing windows and group only consecutive detections."""

import zlib
from datetime import datetime, timedelta

import numpy as np
from sqlalchemy.dialects import postgresql, sqlite

from . import demo, sources
from .database import PredictionLog, query
from .inference import CHANNELS, VERSION, WINDOW_MINUTES
from .schemas import (
    STEP,
    UTC,
    Analysis,
    Event,
    Prediction,
    SliceComparison,
    SliceScore,
    usable_for_analysis,
)


def compare_slices(predictor, samples, start, full_prediction):
    """Diagnostic replays from a saved window. No fetching, logging or score selection."""
    data = np.asarray(samples, dtype=np.float32)
    if data.shape != (WINDOW_MINUTES + 1, len(CHANNELS)):
        raise ValueError("Slice comparison requires a complete five-hour input")
    result = SliceComparison(same_start=[], same_end=[])
    for m in (0, 30, 60, 120, 180):
        duration = 120 + m
        pending = []
        for rows, offset in (
            (result.same_start, 0),
            (result.same_end, WINDOW_MINUTES - duration),
        ):
            first = start + timedelta(minutes=offset)
            row = SliceScore(
                start=first,
                reference=first + timedelta(minutes=120),
                end=first + timedelta(minutes=duration),
                minutes_after=m,
                transformer=full_prediction if duration == WINDOW_MINUTES else None,
            )
            rows.append(row)
            segment = data[offset : offset + duration + 1]
            if duration < WINDOW_MINUTES and usable_for_analysis(segment):
                pending.append((row, segment))
        if pending:
            batch = np.stack([segment for _, segment in pending])
            predictions = predictor.classify(predictor.evaluate_transformer(batch))
            for (row, _), pred in zip(pending, predictions):
                row.transformer = Prediction.model_validate(pred)
    return result


def group_events(records):
    events = []
    for rec in records:
        label = rec.transformer.label
        if label == "background":
            continue
        if events and events[-1].label == label and rec.end - events[-1].last == STEP:
            events[-1].last = rec.end
            events[-1].count += 1
        else:
            events.append(
                Event(id=rec.id, label=label, first=rec.end, last=rec.end, count=1)
            )
    return events


def entry(data, result, source, stop, identity=None):
    return {
        "identity": identity,
        "version": VERSION,
        "source": source,
        "end": stop,
        "created": datetime.now(UTC),
        "label": result["transformer"]["label"],
        "result": result,
        "samples": zlib.compress(data.astype("<f4").tobytes()),
    }


def analyze(db, predictor, period, now):
    start, end = period.bounds(now)
    if period.demo:
        source = demo.SOURCE
        frame, catalog = demo.load_week(start, end)
    else:
        source, frame = sources.collect(start, end, now)
        catalog = []
    values = frame.to_numpy()
    step = int(STEP.total_seconds() // 60)
    valid = {}
    for i in range(WINDOW_MINUTES, len(frame), step):
        window = values[i - WINDOW_MINUTES : i + 1]
        # Never extrapolate a forecast past the last measurements.
        if usable_for_analysis(window):
            stop = frame.index[i].to_pydatetime()
            valid[f"{VERSION}/{source}/{stop.isoformat()}"] = (stop, window)
    if not valid:
        raise sources.NoData(
            "Нет полных пятичасовых окон. Выберите другой период или откройте примеры Wind."
        )
    stmt = query(start, end, source).where(PredictionLog.version == VERSION)
    saved = set(db.scalars(stmt.with_only_columns(PredictionLog.identity)))
    missing = [key for key in valid if key not in saved]
    insert = (
        postgresql.insert
        if db.get_bind().dialect.name == "postgresql"
        else sqlite.insert
    )
    added = 0
    for i in range(0, len(missing), 32):
        keys = missing[i : i + 32]
        batch = np.stack([valid[k][1] for k in keys])
        results = predictor.predict(batch)
        rows = [
            entry(x, r, source, valid[k][0], k) for k, x, r in zip(keys, batch, results)
        ]
        command = (
            insert(PredictionLog)
            .values(rows)
            .on_conflict_do_nothing(index_elements=["identity"])
        )
        added += len(db.scalars(command.returning(PredictionLog.id)).all())
    db.commit()
    records = [
        row.record()
        for row in db.scalars(stmt.order_by(PredictionLog.end))
        if row.identity in valid
    ]
    plot = frame.loc[start:end, ["B", "Bz", "Np", "V", "Tp"]]
    # Keep plot payload bounded. The detail endpoint always returns every minute.
    # Keep every half-hour endpoint clickable. A point labelled 12:00 must
    # never include observations from 12:01 or later.
    stride = next(n for n in (1, 2, 3, 5, 6, 10, 15, 30) if len(plot) <= 2400 * n)
    points = (
        plot.resample(f"{stride}min", origin=start, closed="right", label="right")
        .mean()
        .round(3)
    )
    points = points.astype(object).where(points.notna(), None)
    return Analysis(
        catalog=catalog,
        source=source,
        start=start,
        end=end,
        added=added,
        skipped=(end - start) // STEP + 1 - len(records),
        predictions=records,
        events=group_events(records),
        points=points.rename_axis("time").reset_index().to_dict("records"),
    )
