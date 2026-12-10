"""Resumable window cache and atomic publication of training datasets."""
from hashlib import sha256
import json
import os
from pathlib import Path
from types import CodeType
from uuid import uuid4

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def function_signature(function):
    """Fingerprint function code without notebook cell numbers or file locations."""
    def code_value(value):
        if isinstance(value, CodeType):
            return {
                "code": value.co_code.hex(), "names": value.co_names,
                "vars": value.co_varnames,
                "constants": [code_value(c) for c in value.co_consts],
            }
        if isinstance(value, (tuple, list)):
            return [code_value(v) for v in value]
        if isinstance(value, (set, frozenset)):
            return sorted((code_value(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True))
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return repr(value)
    return digest({"code": code_value(function.__code__),
                   "defaults": repr(function.__defaults__),
                   "kwdefaults": repr(function.__kwdefaults__)})


def file_digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_array(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cached_shape(path, expected):
    """A zero-length array records a previously checked empty window."""
    if not path.is_file():
        return None
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = array.shape
        valid = array.dtype == np.float16 and shape in (expected, (0,))
        del array
        return shape if valid else None
    except (OSError, ValueError, EOFError):
        return None


def build_cache(cache, splits, endpoints, read, window, decompose, config, progress=tqdm):
    """Checkpoint each window; publish config only after every split is complete.

    config includes channels, shape, normalization, code signatures and library
    versions. Changed preprocessing gets a separate namespace. Existing datasets
    stay readable while a replacement is built. One writer per cache is expected.
    """
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    feature_id = digest(config)
    window_root = cache / "windows" / feature_id
    expected = (len(config["channels"]), *config["shape"])
    plans = {}
    sources = {}
    paths = list(dict.fromkeys(Path(p) for group in splits.values() for p in group))
    with progress(paths, desc="Проверка исходных файлов", unit="событ.") as bar:
        for path in bar:
            source_hash = file_digest(path)
            info = pd.read_parquet(path, columns=["event_time", "coarse_label"]).iloc[0]
            sources[path] = (source_hash, str(info.coarse_label))
    for split, group in splits.items():
        plans[split] = [
            {"file": Path(p).name, "sha256": sources[Path(p)][0],
             "ends": [0.] if sources[Path(p)][1] == "background"
             else [float(e) for e in endpoints[split]]}
            for p in group
        ]
    build_id = digest({"features": feature_id, "splits": plans})
    generation = cache / "generations" / build_id
    generation.mkdir(parents=True, exist_ok=True)
    old_config = cache / "config.json"
    if old_config.exists() and "feature_id" not in json.loads(old_config.read_text()):
        print("Старый кэш без параметров нормализации сохранён, но не переиспользуется. "
              "Новые окна будут сохраняться по одному и поддерживать продолжение.", flush=True)

    stats = {}
    for split, group in splits.items():
        records, arrays = [], []
        reused = computed = skipped = 0
        total = sum(len(item["ends"]) for item in plans[split])
        with progress(total=total, desc=split, unit="окон") as bar:
            for event_number, (path, plan) in enumerate(zip(group, plans[split]), 1):
                path = Path(path)
                frame = None
                # Metadata is rebuilt from the source, never inherited from an old split.
                for end in plan["ends"]:
                    key = digest({"source": plan["sha256"], "endpoint_min": end})
                    saved = window_root / key[:2] / f"{key}.npy"
                    shape = cached_shape(saved, expected)
                    bar.set_postfix(event=f"{event_number}/{len(group)}", cached=reused,
                                    new=computed, empty=skipped, refresh=False)
                    if shape is None:
                        # Refresh before a potentially slow SSA decomposition.
                        bar.refresh()
                    if frame is None:
                        frame = read(path)
                    if shape is None:
                        current = window(frame, end)
                        if not np.isfinite(current[config["signals"]].to_numpy()).any():
                            array = np.empty(0, dtype=np.float16)
                        else:
                            image, names = decompose(current)
                            if list(names) != config["channels"]:
                                raise ValueError("Decomposition channel order changed")
                            array = np.asarray(image, dtype=np.float16)
                            if array.shape != expected or not np.isfinite(array).all():
                                raise ValueError(f"Invalid features: {path.name}, endpoint={end}")
                        atomic_array(saved, array)
                        shape = array.shape
                        computed += 1
                    else:
                        reused += 1
                    if shape == (0,):
                        skipped += 1
                    else:
                        # Same endpoint selection as causal_window, without rebuilding its grid.
                        rel = frame.minutes_from_event.to_numpy(float)
                        hi = frame.time.iloc[int(np.argmin(abs(rel - end)))]
                        t = frame.event_time.iloc[0]
                        coarse = str(frame.coarse_label.iloc[0])
                        elapsed = (hi - t).total_seconds()
                        horizon = config.get('detection_horizon_min')
                        positive = (coarse != 'background' and elapsed >= 0
                                    and (horizon is None or elapsed <= float(horizon) * 60))
                        records.append({
                            "event": path.stem, "event_time": t, "coarse_label": coarse,
                            "fine_label": str(frame.fine_label.iloc[0]), "endpoint_min": end,
                            "eventness": int(positive),
                            "lag_s": elapsed if positive else 0.,
                        })
                        arrays.append(saved)
                    bar.update(1)
            bar.set_postfix(cached=reused, new=computed, empty=skipped)
        if not records:
            raise ValueError(f"{split}: no nonempty windows; completed windows remain cached")

        # Stream to disk instead of keeping a full split and np.stack copy in RAM.
        output = generation / f"{split}.npy"
        metadata = generation / f"{split}_meta.parquet"
        marker = generation / f"{split}.complete.json"
        shape = (len(records), *expected)
        ready = False
        if marker.exists() and metadata.exists():
            try:
                check = np.load(output, mmap_mode="r", allow_pickle=False)
                ready = check.shape == shape and check.dtype == np.float16
                ready = ready and len(pd.read_parquet(metadata)) == len(records)
                del check
            except (OSError, ValueError, EOFError):
                pass
        if not ready:
            marker.unlink(missing_ok=True)
            temporary = generation / f".{split}.{uuid4().hex}.npy"
            target = None
            try:
                target = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=shape)
                with progress(arrays, desc=f"{split}: сборка .npy", unit="окон") as bar:
                    for i, source in enumerate(bar):
                        target[i] = np.load(source, allow_pickle=False)
                target.flush()
                del target
                target = None
                os.replace(temporary, output)
                pd.DataFrame(records).to_parquet(metadata, index=False)
                atomic_json(marker, {"windows": len(records), "build_id": build_id})
            finally:
                if target is not None:
                    del target
                temporary.unlink(missing_ok=True)
        stats[split] = {"cached": reused, "computed": computed, "empty": skipped,
                        "windows": len(records), "events": len(group)}
        print(f"{split}: {shape}; из кэша={reused}, новых={computed}, пустых={skipped}", flush=True)
        print(pd.DataFrame(records).coarse_label.value_counts().to_dict(), flush=True)

    published = {**config, "feature_id": feature_id, "build_id": build_id,
                 "storage_dir": str(generation.relative_to(cache)), "sources": plans,
                 "stats": stats}
    # The single pointer switch is the commit: training sees either complete generation.
    atomic_json(cache / "config.json", published)
    print(f"Готово: {generation.resolve()}", flush=True)
    return published
