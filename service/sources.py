"""Minute data in GSE. Historical Wind and recent SOLAR-1 never share a window."""

import gzip
import logging
import re
import ssl
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from functools import lru_cache
from io import BytesIO
from xml.etree import ElementTree

import httpx
import numpy as np
import pandas as pd
import truststore
from scipy.io import netcdf_file

from .inference import CHANNELS

ARCHIVE = "https://archive.data.noaa.gov/satellite-spaceweather/"
RTSW = "https://services.swpc.noaa.gov/json/rtsw/"
HAPI = "https://cdaweb.gsfc.nasa.gov/hapi/data"
SOLAR_START = date(2026, 7, 1)
PRODUCTS = ("MAG/mag-l3", "SWIPS/swips-l2")
log = logging.getLogger(__name__)


class SourceError(Exception):
    pass


class NoData(SourceError):
    """The provider answered, but no usable window is available."""


def _index(client, product, month):
    prefix = f"SWFO/SOLAR-1/{product}/{month}/"
    response = client.get(ARCHIVE, params={"list-type": "2", "prefix": prefix})
    response.raise_for_status()
    files = {}
    for item in ElementTree.fromstring(response.content).findall("{*}Contents"):
        key = item.findtext("{*}Key", "")
        match = re.fullmatch(
            re.escape(prefix)
            + r"oe_[\w-]+_solar1_s(\d{8})T000000Z_e\d+T\d+Z_p\d+T\d+Z_pub\.nc\.gz",
            key,
        )
        if match:
            files[date.fromisoformat(match[1])] = key
    return files


def _minute(times):
    return pd.to_datetime(times, unit="us", origin="1958-01-01", utc=True).floor("min")


def _parse_nc(data, mag):
    with netcdf_file(BytesIO(data), mmap=False) as file:

        def read(name):
            var = file.variables[name]
            values = var[:].astype(np.float32)
            values[values == getattr(var, "_FillValue", -9999)] = np.nan
            return values

        if mag:
            t = _minute(file.variables["time_min"][:])
            v = np.column_stack((read("b_gse_sphr_min")[:, 0], read("b_gse_min")))
            frame = pd.DataFrame(v, index=t, columns=CHANNELS[:4])
        else:
            t = _minute(file.variables["sweep_start_time"][:])
            velocity = read("proton_v_uncorr_gse")
            v = np.column_stack(
                (
                    read("proton_n_uncorr"),
                    np.linalg.norm(velocity, axis=1),
                    velocity,
                    read("proton_t_uncorr"),
                )
            )
            frame = pd.DataFrame(v, index=t, columns=CHANNELS[4:])
    return frame.groupby(level=0).mean()


@lru_cache(maxsize=80)
def _archive_file(key):
    # Only immutable, versioned NOAA objects are cached. Current data is always refreshed.
    with _client() as client:
        response = client.get(ARCHIVE + key)
        response.raise_for_status()
        return _parse_nc(gzip.decompress(response.content), "/MAG/" in key)


def _recent(client):
    def instrument(name, keys):
        response = client.get(RTSW + f"rtsw_{name}_1m.json")
        response.raise_for_status()
        rows = {
            r["time_tag"]: [r[k] for k in keys]
            for r in response.json()
            if r["source"] == "SOLAR1" and r["overall_quality"] == 0
        }
        frame = pd.DataFrame.from_dict(rows, orient="index", columns=keys)
        frame.index = pd.to_datetime(frame.index, utc=True)
        return frame

    mag = instrument("mag", ["bt", "bx_gse", "by_gse", "bz_gse"])
    plasma = instrument(
        "wind",
        [
            "proton_" + k
            for k in ("density", "speed", "vx_gse", "vy_gse", "vz_gse", "temperature")
        ],
    )
    frame = mag.join(plasma, how="outer")
    frame.columns = CHANNELS
    return frame


def _solar(client, start, end, now):
    days = pd.date_range(start.date(), end.date(), freq="D").date
    past = [d for d in days if d < now.date()]
    files = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for month in sorted({d.strftime("%Y/%m") for d in past}):
            for product in PRODUCTS:
                files.update(
                    {
                        (d, product): key
                        for d, key in _index(client, product, month).items()
                    }
                )
        keys = [files[d, p] for d in past for p in PRODUCTS if (d, p) in files]
        frames = list(pool.map(_archive_file, keys))
    pieces = []
    for col in ("B", "V"):
        parts = [f for f in frames if col in f]
        if parts:
            frame = pd.concat(parts)
            pieces.append(frame[~frame.index.duplicated(keep="last")])
    result = pd.concat(pieces, axis=1) if pieces else pd.DataFrame()
    if end > now - timedelta(days=1):
        try:
            result = result.combine_first(_recent(client))
        except httpx.HTTPError:
            if result.empty:
                raise
            log.warning("RTSW unavailable, returning archive coverage only")
    return result


def _wind(client, start, end):
    def fetch(dataset, params, names):
        query = {
            "id": dataset,
            "parameters": "Time," + params,
            "format": "csv",
            "time.min": (start - timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "time.max": (end + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        response = client.get(HAPI, params=query)
        response.raise_for_status()
        if not response.content.strip() or response.content.startswith(b"{"):
            raise NoData("В архиве Wind нет данных за этот период.")
        rows = pd.read_csv(BytesIO(response.content), header=None)
        if len(rows.columns) != len(names) + 1:
            raise SourceError("Неожиданный формат данных NASA Wind.")
        times = pd.to_datetime(rows.pop(0), utc=True)
        rows.columns = names
        rows.index = times
        return rows.sort_index().astype("float32")

    mag = fetch("WI_H0_MFI@0", "BF1,BGSE", CHANNELS[:4])
    plasma = fetch(
        "WI_H1_SWE",
        ",".join(f"Proton_{k}_nonlin" for k in ("V", "VX", "VY", "VZ", "W", "Np")),
        ["V", "Vx", "Vy", "Vz", "W", "Np"],
    )
    mag = mag.mask(mag.abs() > 1e4)
    plasma = plasma.mask(plasma.abs() > 9990)
    plasma["Tp"] = 60.5734578 * plasma.pop("W") ** 2
    grid = pd.date_range(start, end, freq="min")

    def align(frame, seconds):
        return frame[~frame.index.duplicated(keep="last")].reindex(
            grid, method="ffill", tolerance=timedelta(seconds=seconds)
        )

    return align(mag, 90).join(align(plasma, 120))


def _client():
    return httpx.Client(
        verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        timeout=40,
        follow_redirects=True,
    )


def collect(start: datetime, end: datetime, now: datetime):
    """Fetch context for the first endpoint as well as the requested analysis range."""
    # Wind also covers the transition month. Keep one spacecraft per request.
    solar = start.date() >= SOLAR_START
    start = start - timedelta(hours=5)
    try:
        with _client() as client:
            frame = (
                _solar(client, start, end, now) if solar else _wind(client, start, end)
            )
        if frame.empty or not set(CHANNELS).issubset(frame.columns):
            raise NoData(
                "В архиве нет совместных измерений поля и плазмы за этот период."
            )
        frame = frame.reindex(
            index=pd.date_range(start, end, freq="min"), columns=CHANNELS
        )
        frame = frame.replace([np.inf, -np.inf], np.nan)
        for k in ("B", "Np", "V", "Tp"):
            frame[k] = frame[k].where(frame[k] >= 0)
        return ("SOLAR-1" if solar else "Wind"), frame.astype("float32")
    except (
        httpx.HTTPError,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        EOFError,
        ElementTree.ParseError,
    ) as exc:
        log.warning("Archive query failed: %s", exc)
        raise SourceError(
            "Ошибка загрузки данных из архива. Повторите запрос или откройте примеры Wind."
        ) from exc
