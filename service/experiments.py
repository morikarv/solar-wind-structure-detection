"""Import bundled reports and recompute detection metrics without retraining."""

import csv
import json
from datetime import UTC, datetime
from uuid import uuid4

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.dialects import postgresql, sqlite

from . import schemas as s
from .database import Experiment, utc_time
from .inference import ASSETS, THRESHOLD, VERSION
from .metrics import summarize

WIND_VERSION = "windows_v1 / iter7_full / test-508"
WINDOW_FILE = ASSETS.parent / "static/iter7_window_metrics.csv"


def bundled():
    wind = s.WindReport.model_validate_json((ASSETS / "comparison.json").read_bytes())
    paper = s.PaperReport.model_validate_json((ASSETS / "li2020.json").read_bytes())
    with WINDOW_FILE.open(newline="") as stream:
        metrics = [
            s.WindowMetrics.model_validate(row) for row in csv.DictReader(stream)
        ]
    for cohort, version, label in [
        ("wind_test", WIND_VERSION, "Основной тест"),
        (
            "additional",
            "windows_v1 / expanded_events / additional-229",
            "Дополнительная выборка",
        ),
    ]:
        for mode, name, protocol in [
            (
                "prefix",
                "Фиксированное начало",
                "Начало за два часа до каталожной отметки. Признаки рассчитываются по доступной части окна.",
            ),
            (
                "rolling",
                "Скользящее окно",
                "Пять часов измерений перед каждым срезом. Обе границы сдвигаются вместе.",
            ),
        ]:
            rows = [r for r in metrics if r.dataset == cohort and r.mode == mode]
            thresholds = {"iter7_full": THRESHOLD}
            if cohort == "additional":
                thresholds["iter7_v2"] = 0.4
                protocol += " Эти окна не пересекаются по времени с исходной выборкой. Доли классов отличаются от основного теста."
            key = ("wind" if cohort == "wind_test" else "additional") + "-" + mode
            yield (
                key,
                f"{label} · {name}",
                "Wind",
                version,
                mode,
                s.ExperimentParameters(
                    models=list(dict.fromkeys(r.model for r in rows)),
                    protocol=protocol,
                    sample_count=next(r.n for r in rows if r.subset == "all"),
                    horizons=sorted({r.end for r in rows}),
                    thresholds=thresholds,
                    trees=100,
                    source="iter7_window_metrics.csv"
                    + (" + comparison.json" if key == "wind-rolling" else ""),
                ),
                s.ResearchMetrics(
                    windows=rows, wind=wind if key == "wind-rolling" else None
                ),
            )

    notebook = json.loads((ASSETS / "ml_studies.json").read_text())
    yield (
        "ml-notebook",
        "ML · Все итерации",
        "Wind",
        "ML.ipynb / ЧП3 / исходная и расширенная выборки",
        "notebook",
        s.ExperimentParameters(
            models=notebook["models"],
            source="ML.ipynb · разделы 0–7",
            protocol="Сводка сохранённых экспериментов. BA означает Balanced Accuracy. Сравнение на общих окнах представлено в отдельных экспериментах Wind.",
        ),
        s.ResearchMetrics(sections=notebook["sections"]),
    )
    retrained = json.loads((ASSETS / "wind_retrained.json").read_text())
    yield (
        "wind-retrained",
        "Повторное обучение · iter7_full и RF",
        "Wind",
        WIND_VERSION,
        "retraining",
        s.ExperimentParameters(
            models=["iter7_full", "RF_Wind"],
            epochs=len(retrained["epochs"]),
            train_size=retrained["train_size"],
            validation_size=retrained["validation_size"],
            sample_count=retrained["test_size"],
            best_epoch=retrained["best_epoch"],
            batch_size=64,
            learning_rate=0.0012,
            seed=42,
            trees=100,
            thresholds={"iter7_full": THRESHOLD},
            horizons=[0, 30, 60, 120, 180],
            protocol="Обе модели обучены с нуля на одном разбиении. Нормализация временных каналов по обучающей части. Начало за 120 минут до отметки. Эпоха выбрана по среднему F1 события на валидации при +30, +60, +120 и +180 мин. RF обучен на полных окнах. Рабочие веса сервиса сохранены отдельно.",
            source="models/retrain_wind.py · wind_retrained.json",
        ),
        s.ResearchMetrics(epochs=retrained["epochs"], windows=retrained["windows"]),
    )
    history = json.loads((ASSETS / "dino_pretraining_history.json").read_text())
    epochs = [
        s.EpochMetrics(epoch=i, loss=loss, teacher_entropy=entropy)
        for i, (loss, entropy) in enumerate(
            zip(history["loss"], history["teacher_entropy"], strict=True), 1
        )
    ]
    yield (
        "iter6-dino",
        "SolarDINO · Предобучение",
        "Wind",
        "windows_v1 / iter5_multimodal_cache",
        "pretraining",
        s.ExperimentParameters(
            models=["iter6"],
            epochs=len(epochs),
            source="dino_pretraining_history.json",
            protocol="Обучение без меток. По эпохам показаны функция потерь и энтропия учителя. Эти значения не измеряют качество классификации.",
        ),
        s.ResearchMetrics(epochs=epochs),
    )
    yield (
        "li2020",
        "Random Forest · Li et al. (2020)",
        "OMNI",
        "SW_reference_std.txt / sha256=" + paper.sha256,
        "paper",
        s.ExperimentParameters(
            models=["RF_OMNI"],
            protocol="Четыре типа плазмы по часовым данным. В каждом разбиении 75% наблюдений для обучения и 25% для теста. Результаты Wind оцениваются отдельно.",
            sample_count=paper.sample_count,
            trees=paper.trees,
            runs=paper.runs,
            seed=paper.seed,
            source="li2020.json",
        ),
        s.ResearchMetrics(paper=paper),
    )


def initialize(db):
    """Refresh only bundled IDs. Preserve user runs and original import timestamps."""
    insert = (
        postgresql.insert
        if db.get_bind().dialect.name == "postgresql"
        else sqlite.insert
    )
    for key, title, dataset, version, kind, params, metrics in bundled():
        fields = {
            "title": title,
            "dataset": dataset,
            "dataset_version": version,
            "kind": kind,
            "status": "completed",
            "parameters": params.model_dump(mode="json"),
            "metrics": metrics.model_dump(mode="json"),
        }
        command = insert(Experiment).values(
            id=key, builtin=True, saved_at=datetime.now(UTC), **fields
        )
        db.execute(
            command.on_conflict_do_update(
                index_elements=["id"], set_=fields, where=Experiment.builtin.is_(True)
            )
        )
    db.commit()


def metadata(row):
    info = s.ExperimentInfo.model_validate(row)
    info.saved_at = utc_time(info.saved_at)
    return info


def search(db, dataset, kind, limit, offset):
    stmt = select(Experiment)
    if dataset:
        stmt = stmt.where(Experiment.dataset == dataset)
    if kind:
        stmt = stmt.where(Experiment.kind == kind)
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    rows = db.scalars(
        stmt.order_by(Experiment.builtin, Experiment.saved_at.desc(), Experiment.id)
        .offset(offset)
        .limit(limit)
    )
    return s.ExperimentPage(total=total, items=[metadata(row) for row in rows])


def result(row):
    return s.ExperimentResult(
        experiment=metadata(row), metrics=s.ResearchMetrics.model_validate(row.metrics)
    )


def run_threshold(db, threshold):
    raw = json.loads((ASSETS / "threshold_scores.json").read_text())
    truth = np.asarray(raw["truth"])
    if (
        raw["version"] != VERSION
        or truth.shape != (508,)
        or np.bincount(truth).tolist() != [348, 57, 103]
    ):
        raise ValueError("Unexpected Wind test split or checkpoint")
    windows = []
    for end in (30, 60, 120, 180):
        data = raw["horizons"][str(end)]
        # Use the same dtype and >= rule as the inference gate.
        scores = np.asarray(data["event"], dtype=np.float32)
        structure = np.asarray(data["structure"])
        if (
            scores.shape != truth.shape
            or structure.shape != truth.shape
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Invalid cached model outputs")
        windows.append(
            s.WindowMetrics(
                dataset="wind_test",
                subset="all",
                mode="rolling",
                start=end - 300,
                end=end,
                model="iter7_full",
                **summarize(truth, scores >= threshold, structure),
            )
        )
    params = s.ExperimentParameters(
        models=["iter7_full"],
        sample_count=len(truth),
        horizons=[w.end for w in windows],
        thresholds={"iter7_full": threshold},
        source="threshold_scores.json",
        protocol="Изменён только порог обнаружения на сохранённых выходах модели. Пять часов данных на каждом шаге. Подбор по тесту носит исследовательский характер.",
    )
    row = Experiment(
        id="run-" + uuid4().hex,
        title=f"iter7_full · Порог {threshold:.2%}".replace(".", ","),
        dataset="Wind",
        dataset_version=WIND_VERSION,
        kind="threshold",
        status="completed",
        builtin=False,
        saved_at=datetime.now(UTC),
        parameters=params.model_dump(mode="json"),
        metrics=s.ResearchMetrics(windows=windows).model_dump(mode="json"),
    )
    db.add(row)
    db.commit()
    return result(row)
