from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal

import numpy as np
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from . import demo as wind_demo
from .inference import CHANNELS, LABELS, STAGES, VERSION, WINDOW_MINUTES

Label = Literal["background", "SIR_CIR", "CME_ICME"]
Source = Literal["SOLAR-1", "Wind", "Wind-demo", "manual"]
Number = (
    Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-1e9, le=1e9)] | None
)
Sample = Annotated[list[Number], Field(min_length=10, max_length=10)]
STEP = timedelta(minutes=30)
LOOKBACK = timedelta(minutes=WINDOW_MINUTES)


def usable(data):
    valid = np.isfinite(data)
    if valid.mean(0).min() < 0.30:
        return False
    return all(
        np.diff(np.r_[-1, np.flatnonzero(c), len(c)]).max() <= 21 for c in valid.T
    )


def usable_for_analysis(window):
    return usable(window) and np.isfinite(window[-3:]).any(axis=0).all()


class Window(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: AwareDatetime = Field(
        description="Начало окна с часовым поясом. Шаг 1 минута."
    )
    samples: list[Sample] = Field(
        min_length=WINDOW_MINUTES + 1,
        max_length=WINDOW_MINUTES + 1,
        description="301 строка [B, Bx, By, Bz, Np, V, Vx, Vy, Vz, Tp]. GSE, нТл, см⁻³, км/с, К. Пропуски — null.",
    )

    @model_validator(mode="after")
    def check(self):
        self.start = self.start.astimezone(UTC)
        arr = np.array(self.samples, dtype=np.float32)
        if np.any(arr[:, [0, 4, 5, 9]] < 0):
            raise ValueError("B, Np, V и Tp должны быть неотрицательными")
        if not usable(arr):
            raise ValueError("Недостаточно данных или пропуск длиннее 20 минут")
        return self


class Period(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {},
                {"demo": True},
                {"start": "2016-03-10", "end": "2016-03-12"},
            ]
        },
    )
    demo: bool = Field(
        False,
        strict=True,
        description="Использовать локальные измерения Wind за 6–12 марта 2016 года",
    )
    start: date | None = None
    end: date | None = None

    @model_validator(mode="after")
    def validate_period(self):
        if self.start is None and self.end is None:
            return self
        if not self.start or not self.end:
            raise ValueError(
                "Укажите обе даты или отправьте пустой объект для последних семи суток"
            )
        if not date(1995, 1, 1) <= self.start <= self.end <= datetime.now(UTC).date():
            raise ValueError(
                "Укажите даты с 1995 года по сегодня в порядке возрастания"
            )
        if self.demo and not (
            wind_demo.FIRST <= self.start <= self.end <= wind_demo.LAST
        ):
            raise ValueError(
                "Для демо доступны даты с 6 по 12 марта 2016 года включительно"
            )
        if (self.end - self.start).days >= 31:
            raise ValueError("За один запрос можно обработать до 31 дня")
        return self

    def bounds(self, now):
        last = now.replace(minute=now.minute // 30 * 30, second=0, microsecond=0)
        if self.demo and not self.start:
            return (
                datetime.combine(wind_demo.FIRST, datetime.min.time(), UTC),
                datetime.combine(
                    wind_demo.LAST + timedelta(days=1), datetime.min.time(), UTC
                )
                - STEP,
            )
        if not self.start:
            return last - timedelta(days=7) + STEP, last
        first = datetime.combine(self.start, datetime.min.time(), UTC)
        stop = (
            datetime.combine(self.end, datetime.min.time(), UTC)
            + timedelta(days=1)
            - STEP
        )
        return first, min(last, stop)


class Info(BaseModel):
    purpose: str = "Исследование обнаружения и классификации структур солнечного ветра на Wind. Сравнение моделей, срезов и порогов, отдельный эксперимент на OMNI."
    track: Literal["research"] = "research"
    experiments: str = "/experiments"
    version: str = VERSION
    classes: list[Label] = LABELS
    channels: list[str] = CHANNELS
    models: list[str] = [
        "iter7_full",
        "Random Forest Wind (100 деревьев, 40 статистик)",
    ]
    stages: dict[str, list[str]] = STAGES
    subtype_model: str = "iter7_full"


class Health(BaseModel):
    ready: bool


class Scores(BaseModel):
    background: float
    SIR_CIR: float
    CME_ICME: float


class Subtype(BaseModel):
    status: Literal["proxy", "insufficient_test_data"]
    scores: dict[str, float]


class Stages(BaseModel):
    is_event: bool
    event_score: float = Field(
        description="Сумма оценок SIR/CIR и CME/ICME. Лес выбирает итоговый класс по максимуму трёх оценок."
    )
    structure: dict[str, float] | None = Field(
        None, description="Условные оценки типов для обнаруженного события."
    )
    subtypes: dict[str, Subtype] | None = Field(
        None,
        description="Только iter7_full. Для ICME используются косвенные метки. Для FF/FR недостаточно тестовых данных.",
    )


class Prediction(BaseModel):
    label: Label
    scores: Scores
    stages: Stages | None = None  # Records created before v2 have no stages.


class Result(BaseModel):
    transformer: Prediction
    forest: Prediction


class SliceScore(BaseModel):
    start: datetime
    reference: datetime = Field(
        description="Условная отметка через 120 минут после начала среза."
    )
    end: datetime
    minutes_after: Literal[0, 30, 60, 120, 180]
    transformer: Prediction | None = Field(
        description="Оценка iter7_full или null, если на срезе недостаточно измерений."
    )


class SliceComparison(BaseModel):
    same_end: list[SliceScore] = Field(
        description="Последние 2–5 часов к одному моменту."
    )
    same_start: list[SliceScore] = Field(
        description="Накопление данных от одного начала."
    )


class Preview(Result):
    slices: SliceComparison


class Record(Result):
    id: int
    version: str
    source: Source
    start: datetime
    end: datetime
    created: datetime


class Detail(Record):
    samples: list[Sample]
    slices: SliceComparison | None = None


class History(BaseModel):
    total: int
    items: list[Record]


class Event(BaseModel):
    id: int
    label: Label
    first: datetime
    last: datetime
    count: int


class Point(BaseModel):
    time: datetime
    B: float | None
    Bz: float | None
    Np: float | None
    V: float | None
    Tp: float | None


class CatalogEntry(BaseModel):
    time: datetime
    label: Label
    catalog: str


class Analysis(BaseModel):
    catalog: list[CatalogEntry]
    source: Source
    start: datetime
    end: datetime
    skipped: int
    added: int
    points: list[Point]
    predictions: list[Record]
    events: list[Event]


class Metrics(BaseModel):
    balanced_accuracy: float
    macro_f1: float
    recall: Scores
    confusion: list[list[int]]


class StageMetrics(Metrics):
    recall: dict[str, float]
    event_precision: float | None = None
    event_f1: float | None = None


class StageComparison(BaseModel):
    labels: list[str]
    test_size: int
    support: dict[str, int]
    transformer: StageMetrics | None
    forest: StageMetrics | None
    forest_ties: int | None = None


class WindMetrics(BaseModel):
    test_size: int
    transformer: Metrics
    forest: Metrics
    stages: dict[str, StageComparison]


class ComparisonRow(WindMetrics):
    minutes: int
    start_minutes: int
    eligible_count: int
    filtered: WindMetrics = Field(
        description="Общие примеры, которые проходят проверку качества /analyze на всех горизонтах."
    )


class PaperMetrics(BaseModel):
    accuracy: float
    hkss: float
    per_class: dict[str, float]


class PaperReport(BaseModel):
    article: str
    data: str
    sha256: str
    features: list[str]
    class_counts: dict[str, int]
    sample_count: int
    test_count: int
    runs: int
    train_fraction: float
    sklearn: str
    trees: int
    seed: int
    published: PaperMetrics
    reproduced: PaperMetrics
    std: PaperMetrics


class WindReport(BaseModel):
    train_size: int
    test_size: int
    version: str
    labels: list[Label]
    window_minutes: int
    results: list[ComparisonRow]


class Comparison(WindReport):
    li2020: PaperReport = Field(
        description="Отдельный эксперимент с Random Forest на часовых данных OMNI. Метрики не сопоставимы с оценками Wind."
    )


class WindowMetrics(BaseModel):
    dataset: Literal["wind_test", "additional"]
    subset: Literal["all", "common"]
    mode: Literal["rolling", "prefix"]
    start: int
    end: int
    model: Literal["iter7_full", "iter7_v2", "RF_Wind"]
    n: int
    events: int
    sir: int
    detected: int
    false_alarms: int
    event_recall: float
    event_precision: float
    event_f1: float
    event_ba: float
    type_ba: float
    type_accuracy: float
    overall_ba: float
    macro_f1: float
    bg_recall: float
    sir_recall: float
    icme_recall: float


class Example(BaseModel):
    id: str
    start: datetime
    label: Label
    source: str


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class Error(BaseModel):
    detail: str


Dataset = Literal["Wind", "OMNI"]
ExperimentKind = Literal[
    "prefix", "rolling", "pretraining", "paper", "threshold", "notebook", "retraining"
]


class ExperimentParameters(BaseModel):
    models: list[str]
    protocol: str
    sample_count: int | None = None
    horizons: list[int] = Field(default_factory=list)
    thresholds: dict[str, float] = Field(default_factory=dict)
    trees: int | None = None
    runs: int | None = None
    epochs: int | None = None
    train_size: int | None = None
    validation_size: int | None = None
    best_epoch: int | None = None
    batch_size: int | None = None
    learning_rate: float | None = None
    seed: int | None = None
    source: str


class ExperimentInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    title: str
    dataset: Dataset
    dataset_version: str
    kind: ExperimentKind
    status: Literal["completed"]
    builtin: bool
    saved_at: datetime = Field(
        description="Момент записи в БД, UTC. Для архивного отчёта это время импорта."
    )
    parameters: ExperimentParameters


class ExperimentPage(BaseModel):
    total: int
    items: list[ExperimentInfo]


class EpochMetrics(BaseModel):
    epoch: int
    loss: float
    teacher_entropy: float | None = None
    validation_event_f1: float | None = None


class StudyTable(BaseModel):
    title: str
    note: str
    columns: list[str]
    rows: list[list[str]]


class ResearchMetrics(BaseModel):
    sections: list[StudyTable] = Field(default_factory=list)
    windows: list[WindowMetrics] = Field(default_factory=list)
    epochs: list[EpochMetrics] = Field(default_factory=list)
    paper: PaperReport | None = None
    wind: WindReport | None = None


class ExperimentResult(BaseModel):
    experiment: ExperimentInfo
    metrics: ResearchMetrics


class ThresholdRun(BaseModel):
    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"examples": [{"threshold": 0.42}]}
    )
    threshold: float = Field(
        ge=0,
        le=1,
        strict=True,
        allow_inf_nan=False,
        description="Порог события iter7_full. Пересчёт по сохранённым выходам на 508 тестовых окнах Wind.",
    )
