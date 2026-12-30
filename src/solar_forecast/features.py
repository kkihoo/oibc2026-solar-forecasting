"""하루 전 기상 예보를 발전소별 특징 행렬로 바꾼다.

예보는 두 제공사(wa, wb)가 전날 10시와 17시에 한 번씩 발행한다. 표는 [지점, round, ts, 변수...] 형식이다.
시간 이동과 하루 집계는 같은 발행분 안에서만 계산해, 마감 뒤에 나온 예보가 섞이지 않게 한다.
제공사별 기본 변수 목록(base)은 대회 데이터에 딸린 것이라 코드에 두지 않고 인자로 받는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .clock import delivery_date
from .solar import interval_sun

ROUNDS = (10, 17)
SITE_TIME = ["sun_elevation", "sun_azimuth", "sun_cosz", "season_sin", "season_cos", "hour_of_day", "capacity", "latitude", "longitude"]
# 앞뒤 시간과 하루 요약을 붙이는 변수
TEMPORAL = {"wa": ["wa_cloud", "wa_humidity", "wa_rain"],
            "wb": ["wb_cloud", "wb_uv_idx", "wb_rel_hum", "wb_precip_prob", "wb_vis"]}
CEILING = {"wa": [], "wb": ["wb_ceiling"]}
# 전국 평균과 편차를 붙이는 변수
NATIONAL = {"wa": ["wa_cloud", "wa_humidity"], "wb": ["wb_cloud", "wb_uv_idx", "wb_precip_prob", "wb_rel_hum", "wb_vis"]}
# 기본 목록 밖의 예보 변수. 풍향은 사인과 코사인으로만 쓴다
EXTRA = {"wa": ["wa_snow"], "wb": ["wb_ceiling", "wb_wind_gust_spd", "wb_snow", "wb_snow_prob", "wb_ice", "wb_ice_prob",
                                   "wb_rain", "wb_rain_prob", "wb_feel_temp", "wb_wet_bulb_temp"]}
DIRECTION = {"wa": "wa_wind_dir", "wb": "wb_wind_dir"}
PERSIST = {"wa": ["wa_snow", "wa_rain"], "wb": ["wb_snow", "wb_total_liq"]}
SHIFTS = ("m2", "m1", "p1", "p2", "day_mean", "day_min", "day_max")


def _both(names: dict, suffixes) -> list[str]:
    return [f"{c}_{a}" for p in ("wa", "wb") for c in names[p] for a in suffixes]


FAMILY = {
    "temporal": _both(TEMPORAL, SHIFTS),
    "national": [f"{p}_all_{c}_{a}" for p in ("wa", "wb") for c in NATIONAL[p] for a in ("mean", "std")],
    "extra": (EXTRA["wa"] + EXTRA["wb"] + [f"{DIRECTION[p]}_{t}" for p in ("wa", "wb") for t in ("sin", "cos")]
              + _both(CEILING, SHIFTS) + _both(PERSIST, ("dm1", "dm2", "d0n"))),
}


def fill_rounds(f: pd.DataFrame, station: str, flag: str) -> pd.DataFrame:
    """한 발행분이 비면 다른 발행분 값으로 채우고, 채운 행에 flag = 1을 남긴다. 둘 다 마감 전 발행이다."""
    r10 = f[f["round"] == 10].drop(columns="round").set_index([station, "ts"])
    r17 = f[f["round"] == 17].drop(columns="round").set_index([station, "ts"])
    a, b = r10.combine_first(r17).assign(round=10), r17.combine_first(r10).assign(round=17)
    a[flag] = (~a.index.isin(r10.index)).astype("int8")
    b[flag] = (~b.index.isin(r17.index)).astype("int8")
    return pd.concat([a, b]).reset_index()


def add_temporal(f: pd.DataFrame, station: str, cols, day_hours=range(8, 19)) -> pd.DataFrame:
    """같은 발행분(지점, round, 대상일) 안에서 앞뒤 1, 2시간 값과 낮 시간 평균, 최소, 최대를 붙인다."""
    f = f.assign(_dd=delivery_date(f.ts).to_numpy())
    for k in (-2, -1, 1, 2):
        names = {c: f"{c}_{'m' if k < 0 else 'p'}{abs(k)}" for c in cols}
        src = f[[station, "round", "ts", "_dd"] + list(cols)].rename(columns={**names, "_dd": "_dd_src"})
        src["ts"] = src.ts - pd.Timedelta(hours=k)
        f = f.merge(src, on=[station, "round", "ts"], how="left")
        f.loc[f._dd_src != f._dd, list(names.values())] = np.nan  # 대상일이 다르면 다른 발행분이다
        f = f.drop(columns="_dd_src")
    day = f[f.ts.dt.hour.isin(day_hours)].groupby([station, "round", "_dd"])[list(cols)].agg(["mean", "min", "max"])
    day.columns = [f"{c}_day_{a}" for c, a in day.columns]
    return f.merge(day.reset_index(), on=[station, "round", "_dd"], how="left").drop(columns="_dd")


def add_national(f: pd.DataFrame, cols, provider: str) -> pd.DataFrame:
    """같은 발행분과 시각의 전 지점 평균과 표준편차."""
    g = f.groupby(["round", "ts"])[list(cols)].agg(["mean", "std"])
    g.columns = [f"{provider}_all_{c}_{a}" for c, a in g.columns]
    return f.merge(g.reset_index(), on=["round", "ts"], how="left")


def add_persistence(f: pd.DataFrame, station: str, cols, previous: pd.DataFrame | None = None) -> pd.DataFrame:
    """눈과 비의 누적: D-1 01~17시 합(dm1), D-2 하루 합(dm2), D 01~07시 합(d0n). D-1과 D-2 값은 더 이른 발행분이다.

    previous는 f보다 앞선 기간의 같은 표로, 첫 대상일의 dm1과 dm2를 채울 때 쓴다.
    """
    keep = [station, "round", "ts"] + list(cols)
    g = pd.concat([f[keep]] if previous is None else [previous[keep], f[keep]], ignore_index=True)
    g["_dd"], h = delivery_date(g.ts).array, g.ts.dt.hour.to_numpy()
    key = [station, "round", "_dd"]
    f = f.assign(_dd=delivery_date(f.ts).array)
    for name, m, lag in (("dm1", (h >= 1) & (h <= 17), 1), ("dm2", np.ones(len(g), bool), 2), ("d0n", (h >= 1) & (h <= 7), 0)):
        s = g[m].groupby(key)[list(cols)].sum(min_count=1).reset_index()
        s["_dd"] = s["_dd"] + pd.Timedelta(days=lag)
        f = f.merge(s.rename(columns={c: f"{c}_{name}" for c in cols}), on=key, how="left")
    return f.drop(columns="_dd")


def forecast_table(raw: pd.DataFrame, provider: str, base: list[str], previous: pd.DataFrame | None = None) -> pd.DataFrame:
    """제공사 하나의 예보를 지점 단위 특징 표로 바꾼다. previous는 직전 며칠의 원 예보다."""
    p, station = provider, f"{provider}_station"
    cols = sorted(set(base) | set(TEMPORAL[p]) | set(NATIONAL[p]) | set(EXTRA[p]) | {DIRECTION[p]} | set(PERSIST[p]))
    f = fill_rounds(raw[[station, "round", "ts"] + cols], station, f"{p}_filled")
    if previous is not None:
        previous = fill_rounds(previous[[station, "round", "ts"] + PERSIST[p]], station, f"{p}_filled")
    f = add_persistence(f, station, PERSIST[p], previous)
    rad = np.deg2rad(f[DIRECTION[p]].to_numpy(float))
    f[f"{DIRECTION[p]}_sin"], f[f"{DIRECTION[p]}_cos"] = np.sin(rad), np.cos(rad)
    f = add_temporal(add_national(f, NATIONAL[p], p), station, TEMPORAL[p] + CEILING[p])
    num = f.select_dtypes("float64").columns
    f[num] = f[num].astype("float32")
    return f


def site_time_columns(rows: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    """행마다 태양 위치, 계절, 시각, 설비용량, 좌표."""
    s = sites.set_index("site_id").loc[rows.site_id]
    ts = pd.DatetimeIndex(rows.ts)
    lat, lon = s.lat.to_numpy(float), s.lon.to_numpy(float)
    elev, azim, cosz = interval_sun(ts, lat, lon)
    season = 2 * np.pi * ts.day_of_year.to_numpy() / 365.25
    values = [elev, azim, cosz, np.sin(season), np.cos(season), ts.hour.to_numpy(), s.capacity_kw.to_numpy(float), lat, lon]
    return pd.DataFrame(dict(zip(SITE_TIME, values)), index=rows.index).astype("float32")


def daytime(rows: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    """해가 떠 있는 행만 남긴다. 밤 예측은 0으로 고정한다."""
    return rows[site_time_columns(rows, sites).sun_elevation.to_numpy() > 0].reset_index(drop=True)


def feature_frames(rows: pd.DataFrame, sites: pd.DataFrame, wa: pd.DataFrame, wb: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """행(site_id, ts)에 발행분별 예보 특징을 붙인 {10: 표, 17: 표}. 행 순서는 rows와 같다."""
    rows = rows.reset_index(drop=True)
    station = sites.set_index("site_id")[["wa_station", "wb_station"]].loc[rows.site_id].reset_index(drop=True)
    fixed = pd.concat([rows, station, site_time_columns(rows, sites)], axis=1)
    out = {}
    for r in ROUNDS:
        x = fixed
        for f, key in ((wa, "wa_station"), (wb, "wb_station")):
            x = x.merge(f[f["round"] == r].drop(columns="round"), on=[key, "ts"], how="left", validate="many_to_one")
        out[r] = x
    return out


def use_late_issue(X: dict[int, pd.DataFrame], since="2025-01-01") -> dict[int, pd.DataFrame]:
    """since 이후 대상일은 제공사 wb의 10시 발행분 값을 17시 발행분 값으로 바꾼다."""
    late = (delivery_date(X[10].ts).dt.tz_localize(None) >= pd.Timestamp(since)).to_numpy()
    x10 = X[10].copy()
    for c in [c for c in x10.columns if c.startswith("wb_")]:
        v = x10[c].to_numpy().copy()
        v[late] = X[17][c].to_numpy()[late]
        x10[c] = v
    return {10: x10, 17: X[17]}


def design(X: dict[int, pd.DataFrame], base: list[str], families=("temporal", "national", "extra"), shared=()) -> pd.DataFrame:
    """모델 입력 행렬: 두 발행분의 예보 특징, 기본 변수의 발행분 차이(17시 - 10시), 채움 표시, 발전소와 시각, 공통 특징.

    shared는 X[10]에 미리 붙여 둔 발행분과 무관한 열이다(GFS 특징, 유사일 특징 등).
    """
    cols = list(base) + [c for f in families for c in FAMILY[f]]
    flags = ["wa_filled", "wb_filled"]
    return pd.concat([X[10][cols].add_suffix("_r10"), X[17][cols].add_suffix("_r17"),
                      (X[17][list(base)] - X[10][list(base)]).add_suffix("_d"),
                      X[10][flags].add_suffix("_r10"), X[17][flags].add_suffix("_r17"),
                      X[10][SITE_TIME + list(shared)]], axis=1)


def attach_by_time(X: dict[int, pd.DataFrame], table: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """시각으로 찾는 공통 특징(GFS 요약과 격자)을 X[10]에 붙인다. 표에 없는 시각은 결측이다."""
    add = table.reindex(pd.DatetimeIndex(X[10].ts)).set_axis(X[10].index).astype("float32")
    return {10: pd.concat([X[10].drop(columns=table.columns, errors="ignore"), add], axis=1), 17: X[17]}
