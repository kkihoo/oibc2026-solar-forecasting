"""ECMWF AIFS 일사로 GFS 입력을 옮기는 입력 대체.

AIFS 공개 자료는 2025-02-25부터라 학습에 쓸 수 없다. 그래서 모델은 GFS로 학습해 두고, 예측할 때만
GFS 시간별 일사를 AIFS 쪽으로 절반(lam = 0.5) 옮긴다. 두 예보의 밝기 차이는 직전 30일 실행의 비율로 맞춘다.
자료: ECMWF Open Data (CC BY 4.0, 출처 ECMWF).
"""
from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import gfs

S3 = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
MIRROR = "https://storage.googleapis.com/ecmwf-open-data"
STEPS = (18, 24, 30, 36)        # 대상일 03, 09, 15, 21시 KST의 누적 일사
BOX_LAT0, BOX_LON0, BOX_SHAPE = 42.0, 120.0, (49, 61)
MIN_GFS = 20.0                  # GFS 창 합이 이보다 작으면 옮기지 않는다
HOURS = np.arange(6, 21)        # gfs.labels_of의 시
WINDOWS = [np.flatnonzero((HOURS >= a) & (HOURS <= b)) for a, b in ((6, 9), (10, 15), (16, 20))]
J0, I0 = int(round((BOX_LAT0 - gfs.LAT[0]) / 0.25)), int(round((gfs.LON[0] - BOX_LON0) / 0.25))


# 내려받기 ---------------------------------------------------------------
def _listing(prefix: str) -> dict:
    """원본 S3 목록: 키마다 공개 시각, ETag, 크기."""
    body = gfs.http_get(f"{S3}/?list-type=2&prefix={prefix}&max-keys=1000", tries=8).decode()
    field = lambda block, name: re.search(rf"<{name}>([^<]+)</{name}>", block).group(1)
    return {field(b, "Key"): {"last_modified": field(b, "LastModified"), "size": int(field(b, "Size")),
                              "etag": field(b, "ETag").replace("&quot;", "").strip('"')}
            for b in re.findall(r"<Contents>(.*?)</Contents>", body, flags=re.S)}


def _mirror_md5(key: str) -> str | None:
    """미러 파일의 MD5. 미러에 없으면 None."""
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{MIRROR}/{key}", method="HEAD"), timeout=60) as r:
            parts = [p.strip() for line in r.headers.get_all("x-goog-hash") or [] for p in line.split(",")]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    return next((base64.b64decode(p[4:]).hex() for p in parts if p.startswith("md5=")), None)


def _decode(message: bytes, step: int) -> np.ndarray:
    import eccodes
    h = eccodes.codes_new_from_message(message)
    try:
        g = {k: eccodes.codes_get(h, k) for k in ("shortName", "stepRange", "stepType", "units", "Ni", "Nj",
                                                  "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
                                                  "iDirectionIncrementInDegrees")}
        v = eccodes.codes_get_values(h).reshape(g["Nj"], g["Ni"])
    finally:
        eccodes.codes_release(h)
    if (g["shortName"], g["stepRange"], g["stepType"], g["units"]) != ("ssrd", f"0-{step}", "accum", "J m**-2") \
            or abs(g["iDirectionIncrementInDegrees"] - 0.25) > 1e-9 or abs(g["latitudeOfFirstGridPointInDegrees"] - 90) > 1e-9:
        raise ValueError(f"예상과 다른 메시지: {g}")
    j = int(round((90.0 - BOX_LAT0) / 0.25))
    i = int(round(((BOX_LON0 - g["longitudeOfFirstGridPointInDegrees"]) % 360) / 0.25))
    return v[j:j + BOX_SHAPE[0], i:i + BOX_SHAPE[1]].astype(np.float32)


def fetch_run(folder, run: pd.Timestamp) -> None:
    """실행일 00Z의 누적 일사 4개를 저장한다. 공개 시각은 원본에서 읽고, 본문은 원본과 MD5가 같은 미러에서 받는다."""
    prefix = f"{run:%Y%m%d}/00z/aifs-single/0p25/oper/"
    files = _listing(prefix)
    energy, modified = np.full((len(STEPS), *BOX_SHAPE), np.nan, np.float32), [""] * len(STEPS)
    for k, step in enumerate(STEPS):
        key = f"{prefix}{run:%Y%m%d}000000-{step}h-oper-fc"
        if f"{key}.grib2" not in files or f"{key}.index" not in files:
            continue
        origin = files[f"{key}.grib2"]
        source = MIRROR if _mirror_md5(f"{key}.grib2") == origin["etag"] else S3
        rows = [json.loads(x) for x in gfs.http_get(f"{source}/{key}.index", tries=8).decode().splitlines() if x.strip()]
        row, = [r for r in rows if r.get("param") == "ssrd" and r.get("levtype") == "sfc"]
        a, n = int(row["_offset"]), int(row["_length"])
        energy[k] = _decode(gfs.http_get(f"{source}/{key}.grib2", (a, a + n - 1), tries=8), step)
        modified[k] = origin["last_modified"]
    Path(folder).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(gfs.run_path(folder, run), ssrd=energy, last_modified=np.array(modified))


# 입력 대체 ---------------------------------------------------------------
def window_energy(folder, run: pd.Timestamp) -> np.ndarray | None:
    """AIFS의 세 창 에너지 [3, 33, 41] (Wh/m2). 파일이 없거나, 하나라도 마감 뒤에 공개됐으면 None."""
    path = gfs.run_path(folder, run)
    if not path.exists():
        return None
    z = np.load(path)
    if not gfs.published_in_time(z["last_modified"], run).all():
        return None
    a = z["ssrd"].astype(np.float64)[:, J0:J0 + len(gfs.LAT), I0:I0 + len(gfs.LON)]
    e = np.diff(a, axis=0) / 3600.0
    return np.clip(e, 0, None) if np.isfinite(e).all() else None


@lru_cache(maxsize=64)
def _window_pair(gfs_folder, aifs_folder, run: pd.Timestamp):
    """같은 날의 (GFS 창 합, AIFS 창 에너지). 어느 한쪽이라도 없으면 None."""
    e, h = window_energy(aifs_folder, run), gfs.load_hourly(gfs_folder, run)
    if e is None or h is None:
        return None
    g = np.stack([h[ix].sum(axis=0) for ix in WINDOWS])
    return (g, e) if np.isfinite(g).all() else None


def brightness_ratio(gfs_folder, aifs_folder, run: pd.Timestamp, days: int = 30, min_days: int = 14) -> np.ndarray | None:
    """직전 days일 실행에서 창마다 GFS 합 / AIFS 합. 두 예보가 모두 있는 날이 min_days보다 적으면 None."""
    pairs = [p for d in range(1, days + 1) if (p := _window_pair(gfs_folder, aifs_folder, run - pd.Timedelta(days=d)))]
    if len(pairs) < min_days:
        return None
    sum_g, sum_e = sum(g for g, _ in pairs), sum(e for _, e in pairs)
    return np.clip(np.where(sum_e > 0, sum_g / np.where(sum_e > 0, sum_e, 1.0), 1.0), 0.5, 2.0)


def substitute(H: np.ndarray, E: np.ndarray, lam: float = 0.5) -> np.ndarray:
    """GFS 시간별 일사 H [15, 33, 41]의 창 합을 AIFS 창 에너지 E [3, 33, 41] 쪽으로 lam만큼 옮긴다."""
    out = H.astype(np.float64).copy()
    for w, ix in enumerate(WINDOWS):
        G = H[ix].sum(axis=0)
        factor = np.where(np.isfinite(G) & (G >= MIN_GFS), (1 - lam) + lam * E[w] / np.where(G > 0, G, 1.0), 1.0)
        out[ix] = H[ix] * factor[None]
    return out


def substituted_tables(gfs_folder, aifs_folder, start, end, lam: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """실행일 범위의 (요약 특징, 격자 특징). AIFS를 쓸 수 없는 날은 GFS를 그대로 쓴다."""
    summary, grid = [], []
    for run in pd.date_range(start, end, freq="D"):
        H = gfs.load_hourly(gfs_folder, run)
        if H is None:
            continue
        E = window_energy(aifs_folder, run)
        ratio = brightness_ratio(gfs_folder, aifs_folder, run) if E is not None else None
        if ratio is not None:
            H = substitute(H, E * ratio, lam)
        ts = gfs.labels_of(run)
        summary.append(gfs.summary_features(H, ts))
        grid.append(gfs.grid_features(H, ts))
    if not summary:
        raise FileNotFoundError(f"{gfs_folder}에 저장된 GFS 실행이 없다")
    return pd.concat(summary), pd.concat(grid)
