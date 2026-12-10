"""Быстрая и надежная сборка расширенного размеченного датасета и большого корпуса окон для SolarDINO.

Использует только 100% локально доступные данные (eda/cache/windows_v1.npz [2535 x 36ч] +
локально загруженные parquet-файлы с st_blocks > 0), без зависаний на облачных заглушках:

1. Размеченные события (единая 5-часовая сетка [-120, +180] мин, 151 точка, 12 каналов):
   - Базовые: HELIO4CAST ICMECAT v2.3 (Wind, 548 CME_ICME) + SIRCAT v1.0 (Wind, 271 SIR_CIR) + background (1 716);
   - Richardson & Cane ICME Catalog (644 ICME за 1996–2023 гг.);
   - Lan Jian SIR List (1995–2009) и ICME List (1995–2009) из PDF-каталогов;
   - IPShocks + Harvard CfA (дополнительные подтвержденные SIR и CME фронты);
   - Дополнительные чистые фоновые окна (background) из локально доступных непрерывных чанков
     и удаленных спокойных сегментов 36-часовых фоновых рядов (строго >12ч от любого события).

2. Неразмеченный корпус для претрейна SolarDINO (data/features/dino_unlabeled_windows.npz):
   - Нарезка 6 неперекрывающихся 5-часовых окон из каждого 36-часового ряда windows_v1.npz (~15 000 окон)
     + нарезка из всех локально доступных чанков wind_events / wind_native_train_v3 / continuous (~1 000+ окон).
"""
from __future__ import annotations

import os
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'models') not in sys.path:
    sys.path.insert(0, str(ROOT / 'models'))

from iter5.physical_invariants import augment_with_invariants

RAW_COLS = ['B', 'Bx', 'By', 'Bz', 'Np', 'V', 'Vx', 'Vy', 'Vz', 'Tp']


def parse_jian_pdf_timestamps(pdf_path: Path) -> list[pd.Timestamp]:
    """Извлекает временные метки начала событий (Start UT) из PDF каталогов Lan Jian (1995–2009)."""
    raw = pdf_path.read_bytes()
    streams = re.findall(rb'stream\r?\n(.*?)\r?\nendstream', raw, re.DOTALL)
    tokens: list[str] = []
    for s in streams:
        try:
            d = zlib.decompress(s).decode('latin1', errors='ignore')
        except Exception:
            continue
        for bt in re.findall(r'BT(.*?)ET', d, re.DOTALL):
            txt = ''.join(re.findall(r'\(([^()]*)\)', bt)).strip()
            if txt:
                tokens.append(txt)

    cur_year: int | None = None
    all_dts: list[pd.Timestamp] = []
    for tok in tokens:
        ym = re.fullmatch(r'\s*(199[5-9]|200[0-9])\s*', tok)
        if ym:
            cur_year = int(ym.group(1))
            continue
        if cur_year is None:
            continue
        for mo_s, dy_s, hh_s, mm_s in re.findall(r'(\d{2})/(\d{2})\s+(\d{2})(\d{2})', tok):
            mo, dy, hh, mm = int(mo_s), int(dy_s), int(hh_s), int(mm_s)
            if 1 <= mo <= 12 and 1 <= dy <= 31 and 0 <= hh <= 23 and 0 <= mm <= 59:
                try:
                    all_dts.append(pd.Timestamp(year=cur_year, month=mo, day=dy, hour=hh, minute=mm))
                except Exception:
                    pass

    if not all_dts:
        return []
    all_dts = sorted(set(all_dts))
    events = [all_dts[0]]
    for dt in all_dts[1:]:
        if (dt - events[-1]).total_seconds() > 4 * 24 * 3600:
            events.append(dt)
    return events


def clean_raw_array(arr: np.ndarray) -> np.ndarray:
    """Очищает NASA Fill Values и физически невозможные значения с линейной интерполяцией."""
    out = arr.astype(np.float32).copy()
    bad = (~np.isfinite(out)) | (np.abs(out) > 1e8) | (out < -900.0)
    out[bad] = np.nan
    for c, lo, hi in [(0, 0.0, 200.0), (4, 0.0, 300.0), (5, 150.0, 2500.0), (9, 1e3, 1e7)]:
        m = (out[:, c] < lo) | (out[:, c] > hi)
        out[m, c] = np.nan
    T, C = out.shape
    t_idx = np.arange(T)
    for c in range(C):
        valid = np.isfinite(out[:, c])
        if valid.sum() >= 2:
            out[:, c] = np.interp(t_idx, t_idx[valid], out[valid, c])
        elif valid.sum() == 1:
            out[:, c] = out[valid, c][0]
        else:
            out[:, c] = 0.0
    return out


def extract_window_from_df(df: pd.DataFrame, event_dt: pd.Timestamp) -> np.ndarray | None:
    """Извлекает 5-часовое окно [-120, +180] мин (151 точка, шаг 2 мин, 10 каналов) из DataFrame."""
    if 'time' not in df.columns:
        return None
    for col in RAW_COLS:
        if col not in df.columns:
            return None
    times = pd.to_datetime(df['time']).dt.tz_localize(None)
    t_start = event_dt - pd.Timedelta(minutes=120)
    t_end = event_dt + pd.Timedelta(minutes=180)
    mask = (times >= t_start) & (times <= t_end)
    sub = df.loc[mask]
    if len(sub) < 120:
        return None

    sub_times = (times.loc[mask] - event_dt).dt.total_seconds().values / 60.0
    grid = np.linspace(-120.0, 180.0, 151)
    win = np.full((151, 10), np.nan, dtype=np.float32)

    raw_vals = sub[RAW_COLS].to_numpy(dtype=np.float32)
    valid_b = np.isfinite(raw_vals[:, 0]) & (raw_vals[:, 0] > 0) & (raw_vals[:, 0] < 200)
    if valid_b.mean() < 0.5:
        return None

    for c in range(10):
        col_v = raw_vals[:, c]
        ok = np.isfinite(col_v) & (np.abs(col_v) < 1e8) & (col_v > -900.0)
        if ok.sum() >= 5:
            win[:, c] = np.interp(grid, sub_times[ok], col_v[ok])
    return clean_raw_array(win)


def extract_window_from_36h(arr_36h: np.ndarray, anchor_dt: pd.Timestamp, target_dt: pd.Timestamp) -> np.ndarray | None:
    """Извлекает 5-часовое окно [-120, +180] мин вокруг target_dt из 36-часового массива [-1440, +720] мин."""
    offset_min = int(round((target_dt - anchor_dt).total_seconds() / 60.0))
    # Индекс t=0 в 36-часовом массиве = 1440 (т.к. minutes идет от -1440 до +720)
    center_idx = 1440 + offset_min
    start_idx = center_idx - 120
    end_idx = center_idx + 180
    if start_idx < 0 or end_idx >= arr_36h.shape[0]:
        return None
    seg = arr_36h[start_idx : end_idx + 1 : 2, :]  # [151, 10]
    if seg.shape[0] != 151:
        return None
    valid_b = np.isfinite(seg[:, 0]) & (seg[:, 0] > 0) & (seg[:, 0] < 200)
    if valid_b.mean() < 0.5:
        return None
    return clean_raw_array(seg)


def load_hydrated_parquets() -> list[tuple[pd.Timestamp, pd.Timestamp, Path, pd.DataFrame]]:
    """Загружает ТОЛЬКО локально доступные (st_blocks > 0) parquet-файлы Wind."""
    dirs = [
        ROOT / 'models/iter3/data/raw/wind_continuous_v3/validation/chunks',
        ROOT / 'models/iter3/data/raw/wind_continuous_v3/test/chunks',
        ROOT / 'models/iter3/data/raw/wind_shock_blind_v3/5b462aefefd02362/chunks',
        ROOT / 'models/iter3/data/raw/wind_native_train_v3/5ab681974f0598f7/chunks',
        ROOT / 'data/raw/wind_events',
        ROOT / 'models/iter3/data/raw/wind_hierarchical_events',
    ]
    loaded = []
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob('*.parquet')):
            try:
                if os.stat(p).st_blocks == 0:
                    continue
                df = pd.read_parquet(p)
                if 'time' not in df.columns or len(df) < 300:
                    continue
                times = pd.to_datetime(df['time']).dt.tz_localize(None)
                loaded.append((times.iloc[0], times.iloc[-1], p, df))
            except Exception:
                continue
    return loaded


def build_all() -> None:
    t0 = time.time()
    print('=' * 74)
    print('  СБОРКА РАСШИРЕННОГО РАЗМЕЧЕННОГО ДАТАСЕТА + КОРПУСА ОКОН ДЛЯ SOLARDINO')
    print('=' * 74)

    # 1. Загрузка базового 36-часового кэша windows_v1.npz (100% локально!)
    base_meta = pd.read_csv(ROOT / 'data/processed/events_metadata.csv')
    base_meta['event_dt'] = pd.to_datetime(base_meta['event_time'])
    base_win_npz = np.load(ROOT / 'eda/cache/windows_v1.npz')
    X_win36 = base_win_npz['X']  # [2535, 2161, 10]
    minutes = base_win_npz['minutes']
    keep_mask = (minutes >= -120) & (minutes <= 180)
    step_idx = np.arange(0, keep_mask.sum(), 2)

    X_base_10 = np.zeros((len(base_meta), 151, 10), dtype=np.float32)
    X_base_12 = np.zeros((len(base_meta), 151, 12), dtype=np.float32)
    for i in range(len(base_meta)):
        w10 = clean_raw_array(X_win36[i, keep_mask, :][step_idx])
        X_base_10[i] = w10
        X_base_12[i] = augment_with_invariants(w10)

    base_cache = np.load(ROOT / 'data/features/multimodal_cache.npz')
    X_base_norm = np.clip(base_cache['X_time'].astype(np.float32), -15.0, 15.0)

    # Параметры Robust-нормализации (единый масштаб с базовым датасетом)
    meds = np.array([np.median(X_base_12[:, :, c]) for c in range(12)], dtype=np.float32)
    iqrs = np.array([
        max(1e-4, np.percentile(X_base_12[:, :, c], 75) - np.percentile(X_base_12[:, :, c], 25))
        for c in range(12)
    ], dtype=np.float32)

    def normalize_12(arr_12: np.ndarray) -> np.ndarray:
        return np.clip((arr_12 - meds[None, :]) / iqrs[None, :], -15.0, 15.0).astype(np.float32)

    print(f'[1/4] Базовый кэш windows_v1.npz загружен ({time.time()-t0:.1f}s): {len(base_meta)} окон', flush=True)

    # Загружаем локально гидрированные parquet-файлы (~270 файлов, <3 сек!)
    hydrated_pqs = load_hydrated_parquets()
    pq_starts = np.array([a.value for a, _, _, _ in hydrated_pqs], dtype=np.int64)
    pq_ends = np.array([b.value for _, b, _, _ in hydrated_pqs], dtype=np.int64)
    print(f'      Локально доступных parquet-файлов Wind: {len(hydrated_pqs)} ({time.time()-t0:.1f}s)', flush=True)

    # Временные интервалы 36-часовых рядов из windows_v1.npz ([-24h, +12h])
    w36_dts = list(base_meta['event_dt'])
    w36_starts = np.array([(d - pd.Timedelta(hours=24)).value for d in w36_dts], dtype=np.int64)
    w36_ends = np.array([(d + pd.Timedelta(hours=12)).value for d in w36_dts], dtype=np.int64)

    # 2. Сбор всех дополнительных размеченных событий (Richardson-Cane, Lan Jian PDF, IPShocks/CfA)
    print('[2/4] Извлечение новых размеченных событий из каталогов (RC, Lan Jian, IPShocks/CfA)...', flush=True)
    known_event_dts: list[pd.Timestamp] = list(base_meta.loc[base_meta['coarse_label'] != 'background', 'event_dt'])
    all_catalog_dts: list[pd.Timestamp] = list(known_event_dts)
    candidates: list[tuple[pd.Timestamp, str, str, str]] = []

    # 2a. Richardson & Cane ICME
    rc_path = ROOT / 'data/processed/richardson_cane_icme.csv'
    if rc_path.exists():
        rc = pd.read_csv(rc_path)
        for idx_r, row in rc.iterrows():
            dt = pd.to_datetime(row.get('disturbance_time'), errors='coerce')
            if pd.isna(dt):
                dt = pd.to_datetime(row.get('icme_start_time'), errors='coerce')
            if pd.notna(dt):
                dt = dt.tz_localize(None) if dt.tzinfo else dt
                all_catalog_dts.append(dt)
                candidates.append((dt, 'CME_ICME', 'RichardsonCane_ICME', f'RC_ICME_{dt.strftime("%Y%m%dT%H%M")}_{idx_r}'))

    # 2b. Lan Jian SIR & ICME PDFs (1995-2009)
    for pdf_name, label, src, prefix in [
        ('SIR_List_1995_2009_Jian.pdf', 'SIR_CIR', 'LanJian_SIR_1995_2009', 'JIAN_SIR'),
        ('ICME_List_1995_2009_Jian.pdf', 'CME_ICME', 'LanJian_ICME_1995_2009', 'JIAN_ICME'),
    ]:
        p = ROOT / 'data/raw/catalogs' / pdf_name
        if p.exists():
            dts = parse_jian_pdf_timestamps(p)
            print(f'  {pdf_name}: извлечено {len(dts)} событий', flush=True)
            for idx_r, dt in enumerate(dts):
                all_catalog_dts.append(dt)
                candidates.append((dt, label, src, f'{prefix}_{dt.strftime("%Y%m%dT%H%M")}_{idx_r}'))

    # 2c. IPShocks + CfA confirmed SIR shocks
    scr_path = ROOT / 'models/iter3/data/raw/wind_shock_train_v3/fa17a4ed69b55737/shock_catalog_review.csv'
    if scr_path.exists():
        scr = pd.read_csv(scr_path)
        for idx_r, row in scr[scr['coarse_label'] == 'SIR_CIR'].iterrows():
            dt = pd.to_datetime(row.get('shock_time'), errors='coerce')
            if pd.notna(dt):
                dt = dt.tz_localize(None) if dt.tzinfo else dt
                all_catalog_dts.append(dt)
                candidates.append((dt, 'SIR_CIR', 'IPShocks_CfA_SIR', f'SHOCK_SIR_{dt.strftime("%Y%m%dT%H%M")}_{idx_r}'))

    new_meta_rows = []
    new_X_norm = []
    new_X_raw10 = []

    for dt, coarse_lab, source, eid in candidates:
        t_val = dt.value
        if any(abs(t_val - k.value) < 6 * 3600 * 10**9 for k in known_event_dts):
            continue
        t_pre = (dt - pd.Timedelta(hours=2)).value
        t_post = (dt + pd.Timedelta(hours=3)).value

        win10 = None
        used_file = ''

        # Сначала ищем в 36-часовом массиве windows_v1.npz (мгновенно в RAM!)
        m36 = np.where((w36_starts <= t_pre) & (w36_ends >= t_post))[0]
        for idx_36 in m36[:3]:
            win10 = extract_window_from_36h(X_win36[int(idx_36)], w36_dts[int(idx_36)], dt)
            if win10 is not None:
                used_file = f'windows_v1[{int(idx_36)}]'
                break

        # Если нет в windows_v1.npz — ищем в локально загруженных parquet-файлах
        if win10 is None and len(hydrated_pqs) > 0:
            mpq = np.where((pq_starts <= t_pre) & (pq_ends >= t_post))[0]
            for idx_pq in mpq[:3]:
                _, _, fpath, df = hydrated_pqs[int(idx_pq)]
                win10 = extract_window_from_df(df, dt)
                if win10 is not None:
                    used_file = fpath.name
                    break

        if win10 is None:
            continue

        win12 = augment_with_invariants(win10)
        new_X_raw10.append(win10)
        new_X_norm.append(normalize_12(win12))
        known_event_dts.append(dt)
        new_meta_rows.append({
            'event_id': eid,
            'coarse_label': coarse_lab,
            'fine_label': 'UNKNOWN',
            'source': source,
            'event_time': dt.strftime('%Y-%m-%d %H:%M:%S'),
            'file': used_file,
        })

    n_new_cme = sum(1 for r in new_meta_rows if r['coarse_label'] == 'CME_ICME')
    n_new_sir = sum(1 for r in new_meta_rows if r['coarse_label'] == 'SIR_CIR')
    print(f'  Добавлено новых уникальных событий (>6ч): +{n_new_cme} CME_ICME, +{n_new_sir} SIR_CIR', flush=True)

    # 3. Дополнительные чистые фоновые окна (background): >12ч от любых каталожных событий и >6ч друг от друга
    print('[3/4] Извлечение дополнительных чистых фоновых окон (строго >12ч от событий)...', flush=True)
    all_ev_ns = np.array([k.value for k in all_catalog_dts], dtype=np.int64)
    existing_bg_ns = list(base_meta.loc[base_meta['coarse_label'] == 'background', 'event_dt'].astype('int64').values)

    target_new_bg = max(450, int((n_new_cme + n_new_sir) * 2.0))
    added_bg = 0

    # 3a. Из локально загруженных непрерывных и нативных чанков
    for t_min, t_max, fpath, df in hydrated_pqs:
        if added_bg >= target_new_bg:
            break
        cur = t_min + pd.Timedelta(hours=2, minutes=10)
        while cur + pd.Timedelta(hours=3, minutes=10) <= t_max and added_bg < target_new_bg:
            c_ns = cur.value
            if np.min(np.abs(all_ev_ns - c_ns)) > 12 * 3600 * 10**9:
                if min(abs(c_ns - b) for b in existing_bg_ns) > 6 * 3600 * 10**9:
                    win10 = extract_window_from_df(df, cur)
                    if win10 is not None:
                        new_X_raw10.append(win10)
                        new_X_norm.append(normalize_12(augment_with_invariants(win10)))
                        existing_bg_ns.append(c_ns)
                        new_meta_rows.append({
                            'event_id': f'BG_LOCAL_{cur.strftime("%Y%m%dT%H%M")}',
                            'coarse_label': 'background',
                            'fine_label': 'UNKNOWN',
                            'source': 'wind_local_continuous_bg',
                            'event_time': cur.strftime('%Y-%m-%d %H:%M:%S'),
                            'file': fpath.name,
                        })
                        added_bg += 1
            cur += pd.Timedelta(hours=6)

    # 3b. Если нужно добрать до баланса ~2:1, берем удаленный спокойный сегмент (-18ч) из 36-часовых фоновых окон
    if added_bg < target_new_bg:
        bg_indices = np.where(base_meta['coarse_label'].values == 'background')[0]
        for idx_bg in bg_indices:
            if added_bg >= target_new_bg:
                break
            anchor = w36_dts[int(idx_bg)]
            cand_dt = anchor - pd.Timedelta(hours=18)
            c_ns = cand_dt.value
            if np.min(np.abs(all_ev_ns - c_ns)) > 12 * 3600 * 10**9:
                if min(abs(c_ns - b) for b in existing_bg_ns) > 6 * 3600 * 10**9:
                    win10 = extract_window_from_36h(X_win36[int(idx_bg)], anchor, cand_dt)
                    if win10 is not None:
                        new_X_raw10.append(win10)
                        new_X_norm.append(normalize_12(augment_with_invariants(win10)))
                        existing_bg_ns.append(c_ns)
                        new_meta_rows.append({
                            'event_id': f'BG_GAP36_{cand_dt.strftime("%Y%m%dT%H%M")}',
                            'coarse_label': 'background',
                            'fine_label': 'UNKNOWN',
                            'source': 'wind_36h_quiet_gap',
                            'event_time': cand_dt.strftime('%Y-%m-%d %H:%M:%S'),
                            'file': f'windows_v1[{int(idx_bg)}]',
                        })
                        added_bg += 1

    print(f'  Добавлено новых чистых фоновых окон: +{added_bg} background', flush=True)

    # Объединяем и сортируем хронологически
    base_meta_clean = base_meta[['event_id', 'coarse_label', 'fine_label', 'source', 'event_time', 'file']].copy()
    expanded_meta = pd.concat([base_meta_clean, pd.DataFrame(new_meta_rows)], ignore_index=True)
    expanded_meta['event_dt_sort'] = pd.to_datetime(expanded_meta['event_time'])
    sort_order = expanded_meta['event_dt_sort'].argsort().values
    expanded_meta = expanded_meta.iloc[sort_order].drop(columns=['event_dt_sort']).reset_index(drop=True)

    X_all_norm = np.concatenate([X_base_norm, np.stack(new_X_norm, axis=0)], axis=0)[sort_order]
    X_all_raw10 = np.concatenate([X_base_10, np.stack(new_X_raw10, axis=0)], axis=0)[sort_order]

    meta_out = ROOT / 'data/processed/expanded_events_metadata.csv'
    cache_out = ROOT / 'data/features/expanded_multimodal_cache.npz'
    expanded_meta.to_csv(meta_out, index=False)
    np.savez_compressed(cache_out, X_time=X_all_norm.astype(np.float32), X_raw10=X_all_raw10.astype(np.float32))

    print(f'\n  ИТОГО РАСШИРЕННЫЙ РАЗМЕЧЕННЫЙ ДАТАСЕТ: {len(expanded_meta)} окон')
    print('  Распределение классов:', expanded_meta['coarse_label'].value_counts().to_dict())
    print('  Источники:', expanded_meta['source'].value_counts().to_dict(), flush=True)

    # 4. Нарезка большого неразмеченного корпуса для претрейна SolarDINO (~16 000+ окон)
    print('\n[4/4] Нарезка большого неразмеченного корпуса 5-часовых окон для SolarDINO...', flush=True)
    ssl_windows: list[np.ndarray] = []

    # 4a. По 6 неперекрывающихся 5-часовых окон из каждого 36-часового ряда windows_v1.npz (шаг 6ч)
    for i in range(X_win36.shape[0]):
        full_36 = X_win36[i]
        for off in [0, 360, 720, 1080, 1440, 1800]:
            seg = full_36[off : off + 301 : 2, :]
            if seg.shape[0] != 151:
                continue
            valid_b = np.isfinite(seg[:, 0]) & (seg[:, 0] > 0) & (seg[:, 0] < 200)
            if valid_b.mean() < 0.5:
                continue
            ssl_windows.append(normalize_12(augment_with_invariants(clean_raw_array(seg))))

    n_from_36h = len(ssl_windows)
    print(f'  Из 36-часовых рядов windows_v1.npz нарезано: {n_from_36h:,} окон', flush=True)

    # 4b. Из всех локально доступных parquet-файлов (шаг 3 часа)
    for t_min, t_max, _, df in hydrated_pqs:
        cur = t_min + pd.Timedelta(hours=2)
        t_end_max = t_max - pd.Timedelta(hours=3)
        while cur <= t_end_max:
            w10 = extract_window_from_df(df, cur)
            if w10 is not None:
                ssl_windows.append(normalize_12(augment_with_invariants(w10)))
            cur += pd.Timedelta(hours=3)

    n_from_pq = len(ssl_windows) - n_from_36h
    print(f'  Из локальных чанков Wind нарезано:           +{n_from_pq:,} окон', flush=True)

    X_ssl = np.stack(ssl_windows, axis=0).astype(np.float32)
    ssl_out = ROOT / 'data/features/dino_unlabeled_windows.npz'
    np.savez_compressed(ssl_out, X_time=X_ssl)
    print(f'  ИТОГО КОРПУС ДЛЯ ПРЕТРЕЙНА SOLARDINO: {X_ssl.shape} -> {ssl_out}')
    print(f'\nГотово за {(time.time() - t0):.1f}s!')


if __name__ == '__main__':
    build_all()
