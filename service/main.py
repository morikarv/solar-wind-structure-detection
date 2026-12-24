"""HTTP routes and FastAPI dependencies."""

import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AwareDatetime
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from . import experiments, security
from . import schemas as s
from .analysis import analyze, compare_slices, entry, group_events
from .database import Experiment, PredictionLog, database_url, query, sessions
from .inference import ASSETS, VERSION, Predictor
from .sources import NoData, SourceError

STATIC = Path(__file__).parent / "static"
EXAMPLES = json.loads((ASSETS / "examples.json").read_text())


@asynccontextmanager
async def lifespan(app):
    security.settings()
    app.state.sessions = sessions(database_url())
    try:
        with app.state.sessions() as db:
            experiments.initialize(db)
        app.state.predictor = Predictor()
        yield
    finally:
        app.state.sessions.kw["bind"].dispose()


app = FastAPI(
    title="Solar Wind Monitor",
    version="1.4",
    lifespan=lifespan,
    description="Исследование структур солнечного ветра. Начните с GET /experiments. Время в UTC. Для изменения порога в отдельном эксперименте и удаления записей получите JWT через Authorize.",
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.post(
    "/auth/token",
    tags=["Доступ"],
    summary="JWT администратора на 30 минут",
    responses={401: {"model": s.Error}},
)(security.token)


def session(request: Request):
    with request.app.state.sessions() as db:
        yield db


DB = Annotated[Session, Depends(session)]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/info", summary="Назначение сервиса, модели и порядок каналов")
def info() -> s.Info:
    return s.Info()


@app.get(
    "/health", summary="Готовность БД и моделей", responses={503: {"model": s.Error}}
)
def health(db: DB, request: Request) -> s.Health:
    try:
        db.execute(select(PredictionLog.id).limit(1))
        db.execute(select(Experiment.id).limit(1))
    except SQLAlchemyError as exc:
        raise HTTPException(503, "База данных недоступна") from exc
    return s.Health(ready=request.app.state.predictor is not None)


@app.get("/models", summary="Версия, входные каналы и выходные классы")
def models() -> s.Info:
    return info()


def find_experiment(db, experiment_id):
    row = db.get(Experiment, experiment_id)
    if row is None:
        raise HTTPException(404, "Эксперимент не найден")
    return row


@app.get(
    "/experiments",
    tags=["Исследование"],
    summary="Каталог экспериментов с параметрами, версиями данных и статусами",
)
def list_experiments(
    db: DB,
    dataset: s.Dataset | None = None,
    kind: s.ExperimentKind | None = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> s.ExperimentPage:
    """Фильтры совместимы. В total указано число экспериментов до пагинации."""
    return experiments.search(db, dataset, kind, limit, offset)


@app.get(
    "/experiments/{experiment_id}/metrics",
    tags=["Исследование"],
    summary="Метрики эксперимента по срезам, эпохам или итогам",
    responses={404: {"model": s.Error}},
)
def experiment_metrics(experiment_id: str, db: DB) -> s.ExperimentResult:
    """Примеры ID — wind-prefix, wind-rolling, additional-prefix, additional-rolling,
    iter6-dino, li2020, ml-notebook, wind-retrained. В windows subset=all означает всю выборку, common — окна
    с достаточными данными на всех горизонтах. В wind доступны матрицы ошибок
    по этапам, в epochs — динамика SolarDINO, в paper — результаты на OMNI."""
    return experiments.result(find_experiment(db, experiment_id))


@app.post(
    "/experiments",
    tags=["Исследование"],
    summary="Пересчитать метрики iter7_full с заданным порогом и записать результат",
    status_code=201,
    dependencies=[Depends(security.require_admin)],
    responses={k: {"model": s.Error} for k in (401, 403)},
)
def create_experiment(payload: s.ThresholdRun, db: DB) -> s.ExperimentResult:
    """На сохранённых оценках Wind пересчитываются решения для четырёх горизонтов.
    Модель и рабочий порог 0,42 остаются неизменными. Эксперимент не обучает модель."""
    return experiments.run_threshold(db, payload.threshold)


@app.delete(
    "/experiments/{experiment_id}",
    tags=["Исследование"],
    summary="Удалить созданный пользователем эксперимент",
    status_code=204,
    dependencies=[Depends(security.require_admin)],
    responses={k: {"model": s.Error} for k in (401, 403, 404, 409)},
)
def delete_experiment(experiment_id: str, db: DB):
    row = find_experiment(db, experiment_id)
    if row.builtin:
        raise HTTPException(409, "Встроенные результаты доступны только для чтения")
    db.delete(row)
    db.commit()


@app.get(
    "/models/compare",
    summary="Скользящие окна Wind и отдельный эксперимент Li et al. на OMNI",
)
def compare(db: DB) -> s.Comparison:
    """В results обе модели Wind используют 301 отсчёт от start_minutes до minutes.
    Поле filtered ограничивает выборку общими для четырёх горизонтов пригодными окнами.
    В stages оценка по этапам на истинных классах. RF на данных Wind обнаружил событие,
    если его ответ SIR/CIR или CME/ICME. Тип выбирается по этим двум оценкам,
    при равенстве — SIR/CIR. Подтипы есть только у iter7_full. В тесте нет FR.
    Поле li2020 содержит отдельное воспроизведение таблицы 3 для четырёх классов OMNI.
    """
    wind = find_experiment(db, "wind-rolling").metrics["wind"]
    paper = find_experiment(db, "li2020").metrics["paper"]
    return s.Comparison(**wind, li2020=paper)


@app.get(
    "/models/windows",
    summary="Сравнение iter7_full, iter7_v2 и RF на Wind до и после отметки каталога",
)
def windows(db: DB) -> list[s.WindowMetrics]:
    """Границы в минутах относительно каталожной отметки. В режиме prefix начало
    фиксировано на −120 мин, в rolling длина равна пяти часам. Только на дополнительной
    выборке (additional) исключено пересечение со всеми исходными окнами iter7_v2.
    В common оставлены примеры с достаточным покрытием во всех 14 срезах."""
    return [
        s.WindowMetrics.model_validate(item)
        for cohort in ("additional", "wind")
        for mode in ("rolling", "prefix")
        for item in find_experiment(db, cohort + "-" + mode).metrics["windows"]
    ]


@app.get("/examples", summary="Шесть размеченных тестовых окон Wind")
def examples() -> list[s.Example]:
    return [s.Example.model_validate(row) for row in EXAMPLES]


@app.get(
    "/examples/{example_id}",
    summary="Готовый JSON для POST /forward",
    responses={404: {"model": s.Error}},
)
def example(example_id: str) -> s.Window:
    for row in EXAMPLES:
        if row["id"] == example_id:
            return s.Window(start=row["start"], samples=row["samples"])
    raise HTTPException(404, "Пример не найден")


@app.post(
    "/forward",
    status_code=201,
    summary="Оценить одно окно обеими моделями и записать результат",
)
def forward(window: s.Window, request: Request, db: DB) -> s.Record:
    data = np.array(window.samples, dtype=np.float32)
    result = request.app.state.predictor.predict(data[None])[0]
    row = PredictionLog(**entry(data, result, "manual", window.start + s.LOOKBACK))
    db.add(row)
    db.commit()
    return row.record()


@app.post(
    "/analyze",
    summary="Анализ периода включительно. Пустой объект — последние семь суток",
    responses={404: {"model": s.Error}, 502: {"model": s.Error}},
)
def period(payload: s.Period, request: Request, db: DB) -> s.Analysis:
    """До 31 дня. Шаг 30 минут. Первая дата и последняя дата включены.
    С demo=true используем локальный ряд Wind за 6–12 марта 2016 года или указанные дни этой недели.
    Считаются только окна с достаточным покрытием. События — гипотезы модели."""
    try:
        return analyze(db, request.app.state.predictor, payload, datetime.now(s.UTC))
    except NoData as exc:
        raise HTTPException(404, str(exc)) from exc
    except SourceError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/history", summary="Журнал. Фильтры времени относятся к концу окна")
def history(
    db: DB,
    start: AwareDatetime | None = None,
    end: AwareDatetime | None = None,
    label: s.Label | None = None,
    source: s.Source | None = None,
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> s.History:
    if start and end and start > end:
        raise HTTPException(400, "Начало периода позже его конца")
    stmt = query(
        start.astimezone(s.UTC) if start else None,
        end.astimezone(s.UTC) if end else None,
        source,
        label,
    )
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    rows = db.scalars(
        stmt.order_by(PredictionLog.created.desc(), PredictionLog.id.desc())
        .offset(offset)
        .limit(limit)
    )
    return s.History(total=total, items=[row.record() for row in rows])


def find(db, record_id):
    row = db.get(PredictionLog, record_id)
    if row is None:
        raise HTTPException(404, "Запись не найдена")
    return row


def with_slices(row, predictor):
    detail = row.detail()
    if detail.version == VERSION:
        detail.slices = compare_slices(
            predictor, detail.samples, detail.start, detail.transformer
        )
    return detail


@app.get(
    "/current",
    summary="Последнее окно спутника текущей версии без загрузки из сети",
    responses={404: {"model": s.Error}},
)
def current(db: DB, request: Request) -> s.Detail:
    row = db.scalar(
        query()
        .where(
            PredictionLog.source.in_(["Wind", "SOLAR-1"]),
            PredictionLog.version == VERSION,
        )
        .order_by(PredictionLog.end.desc())
        .limit(1)
    )
    if row is None:
        raise HTTPException(404, "Сначала запросите анализ периода")
    return with_slices(row, request.app.state.predictor)


@app.get("/events", summary="Смежные срабатывания одного класса в сохранённых данных")
def events(
    db: DB,
    source: Annotated[s.Source, Query()] = "SOLAR-1",
    start: AwareDatetime | None = None,
    end: AwareDatetime | None = None,
) -> list[s.Event]:
    if start and end and start > end:
        raise HTTPException(400, "Начало периода позже его конца")
    stmt = query(
        start.astimezone(s.UTC) if start else None,
        end.astimezone(s.UTC) if end else None,
        source,
    )
    rows = db.scalars(
        stmt.where(PredictionLog.version == VERSION).order_by(PredictionLog.end)
    )
    return group_events(row.record() for row in rows)


@app.get(
    "/events/{record_id}",
    summary="Первое окно срабатывания с минутными измерениями",
    responses={404: {"model": s.Error}},
)
@app.get(
    "/history/{record_id}",
    summary="Измерения и ответы обеих моделей",
    responses={404: {"model": s.Error}},
)
def detail(record_id: int, db: DB, request: Request) -> s.Detail:
    """В slices показаны независимые оценки iter7_full на части сохранённого окна.
    Предполагаемая отметка находится через 120 минут после начала каждого среза.
    В журнале остаётся исходное решение за пять часов. Для старых версий slices = null."""
    return with_slices(find(db, record_id), request.app.state.predictor)


@app.delete(
    "/history/{record_id}",
    status_code=204,
    dependencies=[Depends(security.require_admin)],
    summary="Удалить одну запись по JWT",
    responses={k: {"model": s.Error} for k in (401, 403, 404)},
)
def remove(record_id: int, db: DB):
    db.delete(find(db, record_id))
    db.commit()


@app.get("/plotly.min.js", include_in_schema=False)
def plotly_js():
    import plotly

    return FileResponse(
        Path(plotly.__file__).parent / "package_data/plotly.min.js",
        media_type="text/javascript",
    )


@app.get(
    "/examples/{example_id}/preview", summary="Проверить пример без записи в журнал"
)
def preview(example_id: str, request: Request) -> s.Preview:
    window = example(example_id)
    predictor = request.app.state.predictor
    result = predictor.predict(np.array([window.samples], np.float32))[0]
    return s.Preview(
        **result,
        slices=compare_slices(
            predictor, window.samples, window.start, result["transformer"]
        ),
    )
