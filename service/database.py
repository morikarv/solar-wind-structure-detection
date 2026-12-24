"""One row per window. Manual calls are logged individually."""

import os
import zlib
from datetime import datetime

import numpy as np
from sqlalchemy import JSON, DateTime, LargeBinary, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .schemas import LOOKBACK, UTC, Detail, Record


class Base(DeclarativeBase):
    pass


def utc_time(value: datetime) -> datetime:
    # SQLite stores a naive UTC timestamp. PostgreSQL may return the session time zone.
    return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)


class PredictionLog(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    identity: Mapped[str | None] = mapped_column(String(100), unique=True)
    version: Mapped[str] = mapped_column(String(50))
    source: Mapped[str] = mapped_column(String(16))
    end: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    created: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    label: Mapped[str] = mapped_column(String(16), index=True)
    result: Mapped[dict[str, object]] = mapped_column(JSON)
    samples: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)

    def record(self):
        stop = utc_time(self.end)
        return Record(
            id=self.id,
            version=self.version,
            source=self.source,
            start=stop - LOOKBACK,
            end=stop,
            created=utc_time(self.created),
            **self.result,
        )

    def detail(self):
        data = np.frombuffer(zlib.decompress(self.samples), dtype="<f4").reshape(
            301, 10
        )
        values = np.where(np.isfinite(data), data.astype(object), None)
        return Detail(**self.record().model_dump(), samples=values.tolist())


def database_url():
    return os.environ.get("DATABASE_URL", "sqlite:///solar.db")


def sessions(url):
    engine = create_engine(url, pool_pre_ping=True)
    return sessionmaker(engine, expire_on_commit=False)


def query(start=None, end=None, source=None, label=None):
    stmt = select(PredictionLog)
    if start:
        stmt = stmt.where(PredictionLog.end >= start)
    if end:
        stmt = stmt.where(PredictionLog.end <= end)
    if source:
        stmt = stmt.where(PredictionLog.source == source)
    if label:
        stmt = stmt.where(PredictionLog.label == label)
    return stmt


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    dataset: Mapped[str] = mapped_column(String(16))
    dataset_version: Mapped[str] = mapped_column(String(128))
    kind: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(24))
    builtin: Mapped[bool]
    saved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    parameters: Mapped[dict[str, object]] = mapped_column(JSON)
    metrics: Mapped[dict[str, object]] = mapped_column(JSON, deferred=True)
