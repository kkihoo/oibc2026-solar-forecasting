"""NOAA GFS 0.25도 일사(DSWRF): 내려받기, 공개 시각 검사, 시간별 복원, 공통 특징.

대상일 D에는 D-1 00Z 실행만 쓴다. 파일마다 S3의 LastModified를 저장해 두고, D-1 17:00 KST(08:00 UTC)보다
늦게 올라온 파일은 결측으로 둔다. 특징은 남한 고정 영역의 값이라 모든 발전소에 같다.
내려받기에는 eccodes가 필요하고, 계정이나 키는 필요 없다.
"""
from __future__ import annotations

import http.client
import os
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from ..clock import TZ
from ..solar import clear_sky_ghi, interval_sun

BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
STEPS = tuple(range(20, 36))               # f021부터 f035가 대상일 06시부터 20시 라벨, f020은 첫 시간 복원용
LAT = 90.0 - 0.25 * np.arange(200, 233)    # 저장 영역 40N에서 32N
LON = 0.25 * np.arange(488, 529)           # 122E에서 132E
KOREA = ((33.0, 38.75), (124.5, 131.0))
LAT_EDGES, LON_EDGES = (33.0, 35.0, 37.0, 38.75), (124.5, 126.75, 129.0, 131.0)  # 3x3 고정 구역
ROWS = np.flatnonzero((LAT >= KOREA[0][0]) & (LAT <= KOREA[0][1]))               # 24개 위도
COLS = np.flatnonzero((LON >= KOREA[1][0]) & (LON <= KOREA[1][1]))               # 27개 경도
KT_MIN_CLEAR = 50.0                        # 맑은 하늘 일사가 이보다 작으면 청명도는 결측
SUMMARY = (["gfs_mean"] + [f"gfs_r{i}" for i in range(9)] + ["gfs_kt_mean"] + [f"gfs_kt_r{i}" for i in range(9)]
           + ["gfs_mean_m1", "gfs_mean_p1", "gfs_kt_day", "gfs_day"])
GRID = [f"gfs_{i:02d}_{j:02d}" for i in range(len(ROWS)) for j in range(len(COLS))]
_DECODE_LOCK = threading.Lock()


# 내려받기 ---------------------------------------------------------------
def http_get(url: str, byte_range: tuple[int, int] | None = None, tries: int = 5) -> bytes:
    """실패하면 간격을 늘려 다시 받는다. 404는 바로 올린다."""
    for k in range(tries):
        try:
            headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120).read()
        except (OSError, http.client.HTTPException) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 404 or k == tries - 1:
                raise
            time.sleep(2 ** k)


def listing(prefix: str) -> dict:
    """S3 목록: {파일 이름: (LastModified, 크기)}."""
    x = ET.fromstring(http_get(f"{BUCKET}/?list-type=2&prefix={prefix}"))
    if x.find("s:IsTruncated", NS).text != "false":
        raise RuntimeError(f"목록이 잘림: {prefix}")
    return {c.find("s:Key", NS).text.rsplit("/", 1)[-1]: (c.find("s:LastModified", NS).text, int(c.find("s:Size", NS).text))
            for c in x.findall("s:Contents", NS)}


def decode(message: bytes, step: int) -> np.ndarray:
    """GRIB 메시지 하나를 저장 영역 [33, 41] W/m2로 푼다. 격자, 변수, 구간이 다르면 ValueError."""
    import eccodes
    with _DECODE_LOCK:  # eccodes는 여러 스레드에서 동시에 부르면 안전하지 않다
        h = eccodes.codes_new_from_message(message)
        try:
            g = {k: eccodes.codes_get(h, k) for k in ("shortName", "Ni", "Nj", "latitudeOfFirstGridPointInDegrees",
                                                      "longitudeOfFirstGridPointInDegrees", "iDirectionIncrementInDegrees",
                                                      "stepRange", "bitmapPresent")}
            v = eccodes.codes_get_values(h)
            if g["bitmapPresent"]:
                v = np.where(v == eccodes.codes_get(h, "missingValue"), np.nan, v)
        finally:
            eccodes.codes_release(h)
    want = (("Ni", 1440), ("Nj", 721), ("latitudeOfFirstGridPointInDegrees", 90.0), ("longitudeOfFirstGridPointInDegrees", 0.0),
            ("iDirectionIncrementInDegrees", 0.25), ("stepRange", f"{block_start(step)}-{step}"))
    if g["shortName"] not in ("sdswrf", "dswrf") or any(g[k] != w for k, w in want):
        raise ValueError(f"예상과 다른 메시지: {g}")
    return v.reshape(721, 1440)[200:233, 488:529].astype(np.float32)


def fetch_run(run: pd.Timestamp) -> dict:
    """실행일 00Z의 구간 평균 일사와 파일별 공개 시각, 상태. 없는 파일은 결측이다."""
    day = run.strftime("%Y%m%d")
    for base in (f"gfs.{day}/00/atmos/", f"gfs.{day}/00/"):  # 2021-03-22 이후 atmos/ 폴더가 생겼다
        files = listing(base + "gfs.t00z.pgrb2.0p25.f0")
        if files:
            break
    average = np.full((len(STEPS), len(LAT), len(LON)), np.nan, np.float32)
    modified, status = [""] * len(STEPS), ["missing"] * len(STEPS)
    for k, step in enumerate(STEPS):
        name = f"gfs.t00z.pgrb2.0p25.f{step:03d}"
        if name not in files or name + ".idx" not in files:
            continue
        modified[k] = files[name][0]
        index = http_get(f"{BUCKET}/{base}{name}.idx").decode().strip().split("\n")
        i = next((i for i, line in enumerate(index) if ":DSWRF:surface:" in line), None)
        if i is None:
            status[k] = "no_dswrf"
            continue
        a = int(index[i].split(":")[1])
        b = int(index[i + 1].split(":")[1]) - 1 if i + 1 < len(index) else files[name][1] - 1
        message = http_get(f"{BUCKET}/{base}{name}", (a, b))
        if message[:4] != b"GRIB" or message[-4:] != b"7777":  # 색인과 본문이 어긋난 재업로드 파일
            status[k] = "bad_grib"
            continue
        average[k], status[k] = decode(message, step), "ok"
    return {"average": average, "last_modified": np.array(modified), "status": np.array(status)}


def run_path(folder, run: pd.Timestamp) -> Path:
    return Path(folder) / f"{run:%Y%m%d}.npz"


def download(folder, start, end) -> None:
    """실행일 start부터 end까지 받아 folder에 저장한다. 이미 받은 날은 건너뛴다."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    for run in pd.date_range(start, end, freq="D"):
        path = run_path(folder, run)
        if path.exists():
            continue
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **fetch_run(run))
        os.replace(tmp, path)


# 공개 시각과 시간별 복원 --------------------------------------------------
def block_start(step: int) -> int:
    """GFS 일사는 6시간 블록 시작부터의 구간 평균이다. 그 블록의 시작 step을 준다."""
    return 6 * ((step - 1) // 6)


def published_in_time(last_modified, run: pd.Timestamp) -> np.ndarray:
    """파일별로 실행일 08:00 UTC(대상일 전날 17:00 KST)까지 공개됐는지."""
    cut = pd.Timestamp(run.date(), tz="UTC") + pd.Timedelta(hours=8)
    return np.array([bool(t) and pd.Timestamp(t) <= cut for t in last_modified])


def hourly(average: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """구간 평균 [16, ...]을 시간별 평균 [15, ...]으로 되돌린다. ok가 거짓인 파일이 쓰이는 시간은 결측이다."""
    a = np.where(ok.reshape(-1, *[1] * (average.ndim - 1)), average.astype(np.float64), np.nan)
    out = []
    for step in STEPS[1:]:
        k, b = step - STEPS[0], block_start(step)
        out.append(a[k] if step - 1 == b else (step - b) * a[k] - (step - 1 - b) * a[k - 1])
    return np.clip(np.array(out), 0, None)


def labels_of(run: pd.Timestamp) -> pd.DatetimeIndex:
    """실행일의 시간별 값이 가리키는 라벨: 대상일 06시부터 20시 KST."""
    t = pd.Timestamp(run.date(), tz="UTC") + pd.to_timedelta(list(STEPS[1:]), unit="h")
    return t.tz_convert(TZ).as_unit("us")


def load_hourly(folder, run: pd.Timestamp) -> np.ndarray | None:
    """저장한 실행을 공개 시각 규칙을 적용한 시간별 격자 [15, 33, 41]로 읽는다. 없으면 None."""
    path = run_path(folder, run)
    if not path.exists():
        return None
    z = np.load(path)
    return hourly(z["average"], (z["status"] == "ok") & published_in_time(z["last_modified"], run))


# 특징 -------------------------------------------------------------------
def region_masks():
    """남한 영역, 3x3 구역, (영역 중심, 구역 중심들)."""
    la, lo = LAT[:, None], LON[None, :]
    inside = lambda v, e, j: (v >= e[j]) & ((v < e[j + 1]) if j + 1 < len(e) - 1 else (v <= e[j + 1]))
    korea = (la >= KOREA[0][0]) & (la <= KOREA[0][1]) & (lo >= KOREA[1][0]) & (lo <= KOREA[1][1])
    regions = [inside(la, LAT_EDGES, i) & inside(lo, LON_EDGES, j) for i in range(3) for j in range(3)]
    centers = [((LAT_EDGES[i] + LAT_EDGES[i + 1]) / 2, (LON_EDGES[j] + LON_EDGES[j + 1]) / 2) for i in range(3) for j in range(3)]
    return korea, regions, ((sum(KOREA[0]) / 2, sum(KOREA[1]) / 2), centers)


def summary_features(H: np.ndarray, ts: pd.DatetimeIndex) -> pd.DataFrame:
    """시간별 격자를 24개 공통 특징으로 요약한다: 영역 평균, 구역 평균, 청명도, 앞뒤 시간, 하루 값."""
    korea, regions, (center, centers) = region_masks()
    doy = ts.day_of_year.to_numpy()

    def clearness(v, c):
        clear = clear_sky_ghi(interval_sun(ts, c[0], c[1])[2], doy)
        return np.where(clear >= KT_MIN_CLEAR, np.clip(v / np.maximum(clear, 1e-9), 0, 1.5), np.nan)

    f = pd.DataFrame(index=ts)
    f["gfs_mean"] = H[:, korea].mean(axis=1)
    for i, m in enumerate(regions):
        f[f"gfs_r{i}"] = H[:, m].mean(axis=1)
    f["gfs_kt_mean"] = clearness(f.gfs_mean.to_numpy(), center)
    for i, c in enumerate(centers):
        f[f"gfs_kt_r{i}"] = clearness(f[f"gfs_r{i}"].to_numpy(), c)
    f["gfs_mean_m1"], f["gfs_mean_p1"] = f.gfs_mean.shift(1), f.gfs_mean.shift(-1)
    f["gfs_kt_day"] = np.nanmean(f.gfs_kt_mean) if f.gfs_kt_mean.notna().any() else np.nan
    f["gfs_day"] = f.gfs_mean.sum(min_count=len(f))
    return f[SUMMARY].astype("float32")


def grid_features(H: np.ndarray, ts: pd.DatetimeIndex) -> pd.DataFrame:
    """남한 범위 24 x 27 격자값 648열."""
    g = H[:, ROWS][:, :, COLS]
    return pd.DataFrame(g.reshape(len(g), -1).astype(np.float32), index=ts, columns=GRID)
