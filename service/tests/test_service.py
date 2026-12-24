from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from service import sources
from service.analysis import compare_slices
from service.export import trailing_window
from service.inference import CHANNELS
from service.li2020 import scores
from service.main import app
from service.schemas import Period


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    with pytest.MonkeyPatch.context() as monkey:
        monkey.setenv(
            "DATABASE_URL",
            "sqlite:///" + str(tmp_path_factory.mktemp("db") / "service.db"),
        )
        monkey.setenv("JWT_SECRET", "abc" * 20)
        monkey.setenv("ADMIN_PASSWORD", "test-pass")
        config = Config(str(Path(__file__).parents[2] / "alembic.ini"))
        command.upgrade(config, "head")
        command.check(config)
        with TestClient(app) as client:
            yield client
        command.downgrade(config, "base")


def test_info_and_validation(api):
    assert api.get("/info").json()["channels"] == CHANNELS
    assert api.get("/health").json() == {"ready": True}
    assert api.get("/docs").status_code == 200
    assert api.get("/models/compare").json()["test_size"] == 508
    for request in [
        {},
        {"samples": [[0] * 10] * 300, "start": "2016-03-10T00:00:00Z"},
        {"samples": [[None] * 10] * 301, "start": "2016-03-10T00:00:00Z"},
    ]:
        assert api.post("/forward", json=request).status_code == 422
    for request in [
        {"start": "2022-10-10"},
        {"end": "2022-10-08", "start": "2022-10-10"},
        {"start": "2016-03-10", "end": "2017-03-10"},
        {"start": "2099-01-01", "end": "2099-01-02"},
        {"from": "2016-03-11"},
    ]:
        assert api.post("/analyze", json=request).status_code == 422


@pytest.mark.parametrize(
    "end, start", [(30, -270), (60, -240), (120, -180), (180, -120)]
)
def test_window_has_fixed_duration_and_no_future(end, start):
    minutes = np.arange(-500, 301)
    sample = minutes[None, :, None].astype(float)
    sample[:, minutes > end] = np.nan
    result = trailing_window(sample, minutes, end)
    assert result.shape == (1, 301, 1)
    np.testing.assert_array_equal(result[0, :, 0], np.arange(start, end + 1))
    with pytest.raises(ValueError):
        trailing_window(sample[:, -100:], minutes[-100:], end)


def test_li_reference_is_separate_from_wind(api):
    report = api.get("/models/compare").json()
    paper = report["li2020"]
    assert paper["class_counts"] == {
        "CHOP": 2881,
        "SBP": 2215,
        "SRRP": 1694,
        "EJECT": 1835,
    }
    assert len(paper["features"]) == 8
    assert paper["runs"] == 100 and paper["train_fraction"] == 0.75
    assert paper["sample_count"] == 8625 and paper["test_count"] == 2157
    assert round(paper["reproduced"]["accuracy"], 3) == paper["published"]["accuracy"]
    assert round(paper["reproduced"]["hkss"], 3) == paper["published"]["hkss"]
    assert paper["std"]["accuracy"] > 0
    # Asymmetric marginals distinguish the paper's HKSS from Cohen's kappa.
    actual = scores(np.array([[6, 1], [2, 1]]))
    assert actual == pytest.approx([0.7, (0.7 - 0.62) / (1 - 0.58), 6 / 7, 1 / 3])


def test_comparison_uses_reference_labels_at_each_stage(api):
    report = api.get("/models/compare").json()
    assert report["version"] == api.get("/info").json()["version"]
    assert [row["minutes"] for row in report["results"]] == [30, 60, 120, 180]
    for row in report["results"]:
        assert row["minutes"] - row["start_minutes"] == report["window_minutes"] == 300
        assert row["test_size"] == report["test_size"] == 508
        assert row["filtered"]["test_size"] == 301 <= row["eligible_count"]
        assert row["filtered"]["stages"]["objectness"]["support"] == {
            "background": 183,
            "event": 118,
        }
        stages = row["stages"]
        assert stages["objectness"]["support"] == {"background": 348, "event": 160}
        assert stages["structure"]["support"] == {"SIR_CIR": 57, "CME_ICME": 103}
        assert stages["sir_shock"]["support"] == {"FF": 2, "FR": 0}
        assert stages["sir_shock"]["transformer"] is None
        for task in ("sheath", "mc", "sir_shock"):
            assert stages[task]["forest"] is None
        for task in ("sheath", "mc"):
            assert stages[task]["test_size"] == 103
        for model in ("transformer", "forest"):
            # Collapse the serving decision to background vs either event type.
            cm = np.array(row[model]["confusion"])
            obj = stages["objectness"][model]
            assert obj["confusion"] == [
                [cm[0, 0], cm[0, 1:].sum()],
                [cm[1:, 0].sum(), cm[1:, 1:].sum()],
            ]
            for stage in stages.values():
                if stage[model] is None:
                    continue
                matrix = np.array(stage[model]["confusion"])
                assert matrix.sum() == stage["test_size"]
                support = [stage["support"][key] for key in stage["labels"]]
                assert matrix.sum(axis=1).tolist() == support
                assert stage[model]["balanced_accuracy"] == pytest.approx(
                    (matrix.diagonal() / support).mean()
                )
    # Same frozen Wind models, last five hours ending at +30 minutes.
    early = report["results"][0]["stages"]
    assert early["objectness"]["transformer"]["confusion"] == [[339, 9], [122, 38]]
    assert early["objectness"]["forest"]["confusion"] == [[338, 10], [105, 55]]
    # Historical iter7_full test report for the full, unmasked window.
    full = report["results"][-1]["stages"]
    for key, value in {
        "structure": 0.8277124850962357,
        "sheath": 0.8174358974358974,
        "mc": 0.7854477611940298,
    }.items():
        assert full[key]["transformer"]["balanced_accuracy"] == pytest.approx(value)
    assert full["objectness"]["transformer"]["confusion"] == [[335, 13], [46, 114]]
    assert full["objectness"]["forest"]["confusion"] == [[327, 21], [55, 105]]


def test_window_experiment_keeps_cohorts_and_horizons_separate(api):
    rows = api.get("/models/windows").json()
    assert len(rows) == 140
    keyed = {
        (r["dataset"], r["subset"], r["mode"], r["end"], r["model"]): r for r in rows
    }
    assert len(keyed) == len(rows)
    for r in rows:
        if r["dataset"] == "wind_test":
            assert r["model"] != "iter7_v2"
        if r["mode"] == "rolling":
            assert r["end"] - r["start"] == 300
        else:
            assert r["start"] == -120
        assert r["event_recall"] == pytest.approx(r["detected"] / r["events"])
        assert r["bg_recall"] == pytest.approx(
            1 - r["false_alarms"] / (r["n"] - r["events"])
        )
        assert r["overall_ba"] == pytest.approx(
            (r["bg_recall"] + r["sir_recall"] + r["icme_recall"]) / 3
        )
    for name in ("iter7_full", "iter7_v2", "RF_Wind"):
        before = keyed["additional", "all", "prefix", -1, name]
        assert (before["n"], before["events"], before["sir"]) == (229, 49, 14)
        assert (
            keyed["additional", "all", "prefix", 180, name]["overall_ba"]
            == keyed["additional", "all", "rolling", 180, name]["overall_ba"]
        )
    for horizon in api.get("/models/compare").json()["results"]:
        for name, model in (("iter7_full", "transformer"), ("RF_Wind", "forest")):
            observed = keyed["wind_test", "all", "rolling", horizon["minutes"], name]
            assert observed["overall_ba"] == pytest.approx(
                horizon[model]["balanced_accuracy"]
            )
    assert api.get("/static/iter7_window_metrics.csv").status_code == 200


def test_predictions_only_expose_applicable_subtypes(api):
    observed = set()
    for example in api.get("/examples").json():
        result = api.get("/examples/" + example["id"] + "/preview").json()
        for model in ("transformer", "forest"):
            pred = result[model]
            stage = pred["stages"]
            assert stage["event_score"] == pytest.approx(
                1 - pred["scores"]["background"], abs=1e-6
            )
            assert stage["is_event"] == (pred["label"] != "background")
            if stage["is_event"]:
                assert sum(stage["structure"].values()) == pytest.approx(1)
            else:
                assert stage["structure"] is None
            if model == "forest" or not stage["is_event"]:
                assert stage["subtypes"] is None
                continue
            sub = stage["subtypes"]
            observed.update(sub)
            if pred["label"] == "SIR_CIR":
                assert set(sub) == {"sir_shock"}
                assert sub["sir_shock"]["status"] == "insufficient_test_data"
            else:
                assert set(sub) == {"sheath", "mc"}
                assert all(item["status"] == "proxy" for item in sub.values())
            for item in sub.values():
                assert sum(item["scores"].values()) == pytest.approx(1)
    assert observed == {"sir_shock", "mc", "sheath"}


def test_inference_auth_and_delete(api):
    data = api.get("/examples/SIR_WIND_GRANDIN_20070427_01").json()
    response = api.post("/forward", json=data)
    assert response.status_code == 201
    result = response.json()
    assert result["transformer"]["label"] == "SIR_CIR"
    assert result["forest"]["label"] == "background"
    for model in ["transformer", "forest"]:
        assert sum(result[model]["scores"].values()) == pytest.approx(1)
    path = f"/history/{result['id']}"
    assert api.get(path).json()["samples"] == data["samples"]
    assert (
        api.get("/history?source=manual&label=SIR_CIR&limit=1").json()["items"][0]
        == result
    )
    assert api.delete(path).status_code == 401
    assert api.delete(path, headers={"Authorization": "Bearer abc"}).status_code == 401
    assert (
        api.post(
            "/auth/token", data={"username": "admin", "password": "wrong"}
        ).status_code
        == 401
    )
    token = api.post(
        "/auth/token", data={"username": "admin", "password": "test-pass"}
    ).json()["access_token"]
    assert (
        api.delete(path, headers={"Authorization": "Bearer " + token}).status_code
        == 204
    )
    assert api.get(path).status_code == 404


def test_slice_replay_uses_only_visible_samples(api):
    item = "/examples/SIR_WIND_GRANDIN_20070427_01"
    window = api.get(item).json()
    before = api.get("/history").json()["total"]
    response = api.get(item + "/preview").json()
    assert api.get("/history").json()["total"] == before
    data = np.array(window["samples"], dtype=np.float32)
    start = datetime.fromisoformat(window["start"])
    model = api.app.state.predictor
    full = response["transformer"]
    for mode, rows in response["slices"].items():
        assert [r["minutes_after"] for r in rows] == [0, 30, 60, 120, 180]
        assert rows[-1]["transformer"] == full
        for row in rows:
            length = row["minutes_after"] + 120
            offset = 0 if mode == "same_start" else 300 - length
            assert datetime.fromisoformat(row["start"]) == start + timedelta(
                minutes=offset
            )
            assert datetime.fromisoformat(row["end"]) == start + timedelta(
                minutes=offset + length
            )
            assert datetime.fromisoformat(row["reference"]) == start + timedelta(
                minutes=offset + 120
            )

    # Alter everything outside a 151-sample input, including a large spike
    # immediately across the boundary. Denoising and STFT must stay local.
    for mode, section in (
        ("same_start", slice(151, None)),
        ("same_end", slice(None, 150)),
    ):
        edited = data.copy()
        edited[section] = 100000
        replay = compare_slices(model, edited, start, full)
        original = response["slices"][mode][1]["transformer"]
        actual = getattr(replay, mode)[1].transformer
        assert original and actual
        assert actual.scores.model_dump() == pytest.approx(original["scores"], abs=1e-6)
        assert actual.stages.is_event == (actual.stages.event_score >= 0.42)
        assert (actual.stages.structure is not None) == actual.stages.is_event


def test_short_slice_missing_measurements_are_not_background(api):
    path = "/examples/SIR_WIND_GRANDIN_20070427_01"
    payload = api.get(path).json()
    payload["samples"][148:151] = [[None] * 10 for _ in range(3)]
    record = api.post("/forward", json=payload).json()
    count = api.get("/history").json()["total"]
    detail = api.get(f"/history/{record['id']}").json()
    assert api.get("/history").json()["total"] == count
    assert detail["slices"]["same_start"][1]["transformer"] is None
    assert detail["slices"]["same_end"][1]["transformer"] is not None
    assert detail["slices"]["same_start"][-1]["transformer"] == record["transformer"]


def test_range_idempotent(api, monkeypatch):
    x = api.get("/examples/SIR_WIND_GRANDIN_20070427_01").json()["samples"]

    def collect(start, end, now):
        grid = pd.date_range(start - timedelta(hours=5), end, freq="min")
        arr = np.resize(np.array(x, dtype="float32"), (len(grid), 10))
        arr[600:650] = np.nan
        return "Wind", pd.DataFrame(arr, columns=CHANNELS, index=grid)

    monkeypatch.setattr(sources, "collect", collect)
    payload = {"start": "2016-03-10", "end": "2016-03-10"}
    first = api.post("/analyze", json=payload).json()
    assert first["skipped"] > 0
    assert 0 < first["added"] == 48 - first["skipped"]
    assert first["events"] and first["points"][0]["time"] == "2016-03-10T00:00:00Z"
    assert api.get(f"/events/{first['events'][0]['id']}").json()["samples"] == x
    assert api.get("/events?source=Wind").json() == first["events"]
    assert api.get("/current").json()["id"] == first["predictions"][-1]["id"]
    again = api.post("/analyze", json=payload).json()
    assert again["added"] == 0 and again["predictions"] == first["predictions"]
    assert len(api.get("/history?limit=3&offset=1&source=Wind").json()["items"]) == 3
    assert api.get("/history?limit=0").status_code == 422


def test_seven_days():
    start, end = Period().bounds(datetime(2026, 12, 24, 16, 21, tzinfo=UTC))
    assert end == datetime(2026, 12, 24, 16, tzinfo=UTC)
    assert (end - start) // timedelta(minutes=30) + 1 == 336


def test_failure_does_not_log(api, monkeypatch):
    def offline(*args):
        raise sources.SourceError("Нет данных")

    total = api.get("/history").json()["total"]
    monkeypatch.setattr(sources, "collect", offline)
    assert api.post("/analyze", json={}).status_code == 502
    assert api.get("/history").json()["total"] == total


def test_web(api):
    assert "Последние 7 дней" in api.get("/").text
    assert api.get("/plotly.min.js").status_code == 200
    before = api.get("/history").json()["total"]
    for row in api.get("/examples").json():
        assert api.get("/examples/" + row["id"] + "/preview").status_code == 200
    assert api.get("/history").json()["total"] == before


def test_no_measurements(api, monkeypatch):
    def missing(*args):
        raise sources.NoData("Нет доступных окон")

    monkeypatch.setattr(sources, "collect", missing)
    assert api.post("/analyze", json={}).status_code == 404


def test_read_swips():
    import tempfile

    from scipy.io import netcdf_file

    with tempfile.TemporaryFile() as temp, netcdf_file(temp, "w") as archive:
        archive.createDimension("sweep", 2)
        archive.createDimension("coordinate", 3)
        archive.createVariable("sweep_start_time", "d", ("sweep",))[:] = [
            0,
            60_000_000,
        ]
        archive.createVariable("proton_n_uncorr", "f", ("sweep",))[:] = [4, -9999]
        archive.createVariable("proton_t_uncorr", "f", ("sweep",))[:] = [
            10_000,
            20_000,
        ]
        archive.createVariable("proton_v_uncorr_gse", "f", ("sweep", "coordinate"))[
            :
        ] = [[-300, 400, 0], [-9999, 0, 0]]
        archive.flush()
        temp.seek(0)
        content = temp.read()
    rows = sources._parse_nc(content, False)
    assert rows.index[0] == datetime(1958, 1, 1, tzinfo=UTC)
    assert rows.V.iloc[0] == 500
    assert np.isnan(rows.Np.iloc[1]) and np.isnan(rows.V.iloc[1])


def test_wind_channels():
    import httpx

    def reply(request):
        params = request.url.params
        if params["id"] == "WI_H1_SWE":
            assert params["parameters"].endswith("Proton_W_nonlin,Proton_Np_nonlin")
            return httpx.Response(200, text="2016-03-10T00:00:00Z,405,-400,21,6,40,5\n")
        return httpx.Response(200, text="2016-03-10T00:00:00Z,10,6,0,-8\n")

    start = datetime(2016, 3, 10, tzinfo=UTC)
    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        data = sources._wind(client, start, start + timedelta(minutes=3))
    assert data.Vx.iloc[0] == -400 and data.Np.iloc[0] == 5
    assert data.Tp.iloc[0] == pytest.approx(60.5734578 * 40**2)
    assert data.iloc[-1].isna().all()


def test_local_week(api, monkeypatch):
    def no_network(*args):
        pytest.fail("Offline demo must not contact the archives")

    monkeypatch.setattr(sources, "collect", no_network)
    before = api.get("/current")
    result = api.post("/analyze", json={"demo": True})
    assert result.status_code == 200
    week = result.json()
    assert week["source"] == "Wind-demo"
    assert week["start"] == "2016-03-06T00:00:00Z"
    assert week["end"] == "2016-03-12T23:30:00Z"
    assert len(week["predictions"]) == week["added"] == 336 - week["skipped"]
    assert week["events"]
    points = {p["time"]: p for p in week["points"]}
    assert all(r["end"] in points for r in week["predictions"])
    assert week["points"][-1]["time"] == week["end"]
    # Every plotted mean ends at its timestamp, including when zoomed out.
    saved = api.get(f"/history/{week['predictions'][-1]['id']}").json()
    last = saved["end"]
    last_five = np.array(saved["samples"][-5:], dtype=float)
    assert points[last]["B"] == pytest.approx(np.nanmean(last_five[:, 0]), abs=0.00051)
    assert [r["time"] for r in week["catalog"]] == [
        "2016-03-06T03:00:00Z",
        "2016-03-11T04:00:00Z",
    ]
    for entry in week["catalog"]:
        assert entry["label"] == "SIR_CIR" and entry["catalog"] == "SIRCAT"
        start = datetime.fromisoformat(entry["time"]) - timedelta(hours=2)
        row = next(
            r
            for r in week["predictions"]
            if datetime.fromisoformat(r["start"]) == start
        )
        assert len(api.get(f"/history/{row['id']}").json()["samples"]) == 301
    assert api.get("/history?source=Wind-demo").json()["total"] == len(
        week["predictions"]
    )
    assert api.get("/current").json() == before.json()
    day = api.post(
        "/analyze", json={"demo": True, "start": "2016-03-11", "end": "2016-03-11"}
    ).json()
    assert day["added"] == 0 and day["catalog"] == week["catalog"][1:]
    assert day["predictions"] == [
        r for r in week["predictions"] if r["end"].startswith("2016-03-11")
    ]
    assert (
        api.post(
            "/analyze", json={"demo": True, "start": "2016-03-12", "end": "2016-03-13"}
        ).status_code
        == 422
    )


def test_research_catalog_and_reports(api):
    assert api.get("/info").json()["track"] == "research"
    page = api.get("/experiments").json()
    assert page["total"] == len(page["items"]) == 8
    items = {x["id"]: x for x in page["items"]}
    assert set(items) == {
        "wind-prefix",
        "wind-rolling",
        "additional-prefix",
        "additional-rolling",
        "li2020",
        "iter6-dino",
        "ml-notebook",
        "wind-retrained",
    }
    for key, item in items.items():
        assert (
            item["status"] == "completed"
            and item["builtin"]
            and item["dataset_version"]
        )
        assert item["parameters"]["models"]
        detail = api.get(f"/experiments/{key}/metrics").json()
        assert detail["experiment"] == item
        report = detail["metrics"]
        if item["kind"] in ("prefix", "rolling"):
            expected = [
                r
                for r in api.get("/models/windows").json()
                if r["mode"] == item["kind"]
                and r["dataset"]
                == ("additional" if key.startswith("additional") else "wind_test")
            ]
            assert report["windows"] == expected
        if key == "wind-rolling":
            assert (
                report["wind"]["results"]
                == api.get("/models/compare").json()["results"]
            )
        if key == "li2020":
            assert report["paper"] == api.get("/models/compare").json()["li2020"]
        if key == "iter6-dino":
            assert [r["epoch"] for r in report["epochs"]] == list(range(1, 7))
            assert report["epochs"][-1]["loss"] == pytest.approx(1.3570476220)
    first, second = [
        api.get(f"/experiments?kind=prefix&dataset=Wind&limit=1&offset={n}").json()
        for n in (0, 1)
    ]
    assert first["total"] == second["total"] == 2
    assert first["items"][0]["id"] != second["items"][0]["id"]
    assert api.get("/experiments?dataset=OMNI").json()["total"] == 1
    assert api.get("/experiments?limit=0").status_code == 422
    assert api.get("/experiments/missing/metrics").status_code == 404


def test_threshold_run_lifecycle(api):
    from service.experiments import initialize

    path = "/experiments"
    assert api.post(path, json={"threshold": 0.42}).status_code == 401
    assert api.delete(path + "/wind-prefix").status_code == 401
    token = api.post(
        "/auth/token", data={"username": "admin", "password": "test-pass"}
    ).json()["access_token"]
    headers = {"Authorization": "Bearer " + token}
    assert api.delete(path + "/wind-prefix", headers=headers).status_code == 409
    for invalid in [-1, 1.1, True, "0.42"]:
        assert (
            api.post(path, json={"threshold": invalid}, headers=headers).status_code
            == 422
        )
    archived = api.get("/models/compare").json()
    created = api.post(path, json={"threshold": 0.42}, headers=headers)
    assert created.status_code == 201
    data = created.json()
    key = data["experiment"]["id"]
    assert not data["experiment"]["builtin"]
    for row, base in zip(data["metrics"]["windows"], archived["results"], strict=True):
        assert row["end"] == base["minutes"]
        matrix = base["stages"]["objectness"]["transformer"]["confusion"]
        assert row["detected"] == matrix[1][1] and row["false_alarms"] == matrix[0][1]
        assert row["overall_ba"] == pytest.approx(
            base["transformer"]["balanced_accuracy"]
        )
    with api.app.state.sessions() as db:
        initialize(db)
    assert api.get(f"{path}/{key}/metrics").json() == data
    assert api.get(path + "?kind=threshold").json()["total"] == 1
    more = api.post(path, json={"threshold": 0.0}, headers=headers).json()
    assert all(
        r["false_alarms"] == 348 and r["detected"] == 160
        for r in more["metrics"]["windows"]
    )
    assert api.get("/models/compare").json() == archived
    for run in [key, more["experiment"]["id"]]:
        assert api.delete(f"{path}/{run}", headers=headers).status_code == 204
        assert api.get(f"{path}/{run}/metrics").status_code == 404
    assert api.get(path).json()["total"] == 8


def test_notebook_experiments(api):
    details = api.get("/experiments/ml-notebook/metrics").json()
    chapters = details["metrics"]["sections"]
    assert len(chapters) == 11
    models = details["experiment"]["parameters"]["models"]
    assert len(models) == 13
    assert [r[0] for r in chapters[0]["rows"]] == models
    assert chapters[0]["rows"][-1][1] == "BA типа"
    assert all(len(r) == len(t["columns"]) for t in chapters for r in t["rows"])


def test_retraining_has_separate_metrics(api):
    result = api.get("/experiments/wind-retrained/metrics").json()
    p = result["experiment"]["parameters"]
    assert (p["train_size"], p["validation_size"], p["sample_count"]) == (
        1625,
        402,
        508,
    )
    epochs = result["metrics"]["epochs"]
    assert len(epochs) == 12
    assert (
        p["best_epoch"] == max(epochs, key=lambda e: e["validation_event_f1"])["epoch"]
    )
    archived = api.get("/models/windows").json()
    rows = result["metrics"]["windows"]
    assert len(rows) == 10
    for r in rows:
        assert r["mode"] == "prefix" and r["start"] == -120
        assert r["events"] == 160 and r["n"] == 508
        assert r["event_recall"] == pytest.approx(r["detected"] / r["events"])
        assert r["event_f1"] == pytest.approx(
            2 * r["detected"] / (r["detected"] + r["events"] + r["false_alarms"])
        )
        if r["model"] == "RF_Wind":
            original = next(
                o
                for o in archived
                if all(
                    o[k] == r[k] for k in ("dataset", "model", "subset", "mode", "end")
                )
            )
            assert r["overall_ba"] == pytest.approx(original["overall_ba"])
