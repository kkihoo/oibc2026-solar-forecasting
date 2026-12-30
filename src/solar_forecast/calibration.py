"""집합 합계 보정기.

    보정된 예측 = max(0, B + C x (theta x S + h(z)))

B는 발전소 예측의 집합 합, C는 집합 설비용량이다. h는 잎 4개짜리 트리 25그루로 된 얕은 LightGBM이고,
S는 한낮의 앞뒤 시간과 비교한 오목함이다. 배열 모양은 (시각, 집합 2개, 특징)이다.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from .clock import PEAK_HOURS, TZ
from .scoring import GROUPS
from .solar import interval_sun

PARAMS = dict(objective="regression_l1", num_leaves=4, max_depth=2, learning_rate=0.05, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=1.0, reg_lambda=0.0, random_state=0,
              deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1)
TREE_CHOICES = (25, 50, 100, 200, 400)
TREES = 25                 # 최종 제출에서 고른 트리 수
INPUTS = ["load", "cosz", "wb_cloud", "wa_cloud", "wb_uv", "wb_cloud_change"]  # load = B / C
COSZ_MIN = 0.10
DRY_LIMIT, DRY_CAP = 1.0, 30


# 입력 -------------------------------------------------------------------
def station_weather(wa: pd.DataFrame, wb: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """보정기에 쓰는 지점별 예보: 17시 발행 운량과 자외선 지수, 제공사 wb의 10시 발행 운량."""
    a = wa.loc[wa["round"] == 17, ["wa_station", "ts", "wa_cloud"]]
    b17 = wb.loc[wb["round"] == 17, ["wb_station", "ts", "wb_cloud", "wb_uv_idx"]].rename(columns={"wb_uv_idx": "wb_uv"})
    b10 = wb.loc[wb["round"] == 10, ["wb_station", "ts", "wb_cloud"]].rename(columns={"wb_cloud": "early_cloud"})
    return a, b17.merge(b10, on=["wb_station", "ts"], how="outer", validate="one_to_one")


def group_inputs(pred: pd.DataFrame, sites: pd.DataFrame, comp: pd.Series, weather, hours: pd.DatetimeIndex) -> dict:
    """발전소 예측(site_id, ts, kwh)을 집합 합 B와 용량 가중 기상 평균 Z로 모은다. 실적은 쓰지 않는다."""
    s = sites.assign(group=sites.site_id.map(comp))
    if s.group.isna().any() or set(s.group) != set(GROUPS):
        raise ValueError("배정에 없는 발전소가 있거나 한 집합이 비어 있다")
    G = pd.MultiIndex.from_product([s.site_id, hours], names=["site_id", "ts"]).to_frame(index=False).merge(
        s[["site_id", "group", "capacity_kw", "lat", "lon", "wa_station", "wb_station"]], on="site_id")
    elev, _, cosz = interval_sun(pd.DatetimeIndex(G.ts), G.lat.to_numpy(), G.lon.to_numpy())
    G = (G.assign(day=elev > 0, cosz=np.clip(cosz, 0, None))
          .merge(weather[0], on=["wa_station", "ts"], how="left").merge(weather[1], on=["wb_station", "ts"], how="left")
          .merge(pred[["site_id", "ts", "kwh"]], on=["site_id", "ts"], how="left", validate="one_to_one"))
    if G.kwh.isna().any():
        raise ValueError("발전소 예측이 비어 있다")
    G["wb_cloud_change"] = G.wb_cloud - G.early_cloud
    cols, key = INPUTS[1:], [G.group, G.ts]
    num = G[cols].astype("float64").mul(G.capacity_kw, axis=0).groupby(key).sum()
    den = G[cols].notna().mul(G.capacity_kw, axis=0).groupby(key).sum()   # 예보가 있는 발전소만으로 평균한다
    mean = num / den.where(den > 0)
    C = s.groupby("group").capacity_kw.sum().reindex(list(GROUPS)).to_numpy(float)
    stack = lambda S: np.stack([S.loc[g].reindex(hours).to_numpy() for g in GROUPS], axis=1)
    B, day = stack(G.groupby(key).kwh.sum()).astype(float), stack(G.groupby(key).day.any()).astype(bool)
    if (B[~day] != 0).any():
        raise ValueError("밤 시간의 예측 합이 0이 아니다")
    return {"hours": hours, "B": B, "C": C, "day": day, "Z": np.stack([B / C] + [stack(mean[c]) for c in cols], axis=-1)}


def gfs_day_features(summary: pd.DataFrame) -> pd.DataFrame:
    """GFS 요약표에서 하루 청명도, 현재 청명도, 구역 간 편차를 뽑는다."""
    kt = summary[[f"gfs_kt_r{i}" for i in range(9)]].to_numpy(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 모든 구역이 결측인 시각은 결측으로 둔다
        spread = np.nanstd(kt, axis=1)
    spread[np.isfinite(kt).sum(axis=1) < 2] = np.nan
    return pd.DataFrame({"kt_day": summary.gfs_kt_day.to_numpy(float), "kt_now": summary.gfs_kt_mean.to_numpy(float),
                         "kt_spread": spread}, index=summary.index)


def dry_spell(rain: pd.Series) -> pd.DataFrame:
    """전국 평균 하루 강수 예보(mm)로 만든 대상일별 비 안 온 날 수(최대 30)와 직전 7일 강수 합. 모듈 오염의 대리 변수다."""
    a = rain.to_numpy()
    dry, count = np.zeros(len(a)), 0
    for i in range(len(a)):
        dry[i] = min(count, DRY_CAP)
        count = count + 1 if (np.isfinite(a[i]) and a[i] < DRY_LIMIT) else 0
    return pd.DataFrame({"dry_days": dry, "rain_7d": rain.rolling(7, min_periods=5).sum().shift(1).to_numpy()}, index=rain.index)


def add_shared(D: dict, table: np.ndarray) -> dict:
    """두 집합에 같은 값인 특징 (시각, p)을 Z 끝에 붙인다."""
    return {**D, "Z": np.concatenate([D["Z"], np.repeat(np.asarray(table, float)[:, None, :], D["Z"].shape[1], axis=1)], axis=2)}


def _delivery_day(hours) -> np.ndarray:
    return np.asarray((pd.DatetimeIndex(hours).tz_convert(TZ) - pd.Timedelta(hours=1)).normalize().asi8)


def neighbour_shape(D: dict) -> np.ndarray:
    """(시각, 집합, 2): 같은 날 앞뒤 시간과 비교한 오목함 S와 곡률. 이웃이 없으면 자기 값을 쓴다."""
    h = pd.DatetimeIndex(D["hours"])
    step = np.diff(h.asi8)
    if len(step) and not (step == step[0]).all():
        raise ValueError("시간 격자가 이어져 있어야 한다")
    day_id = _delivery_day(h)
    b, cz = D["Z"][:, :, 0], np.nan_to_num(D["Z"][:, :, 1])
    ok = D["day"] & (cz >= COSZ_MIN)
    r = np.where(ok, b / np.where(ok, cz, 1.0), np.nan)
    same_prev = np.r_[False, day_id[1:] == day_id[:-1]][:, None]
    same_next = np.r_[day_id[:-1] == day_id[1:], False][:, None]
    prev = np.where(same_prev, np.r_[r[:1], r[:-1]], np.nan)
    nxt = np.where(same_next, np.r_[r[1:], r[-1:]], np.nan)
    prev, nxt = np.where(np.isnan(prev), r, prev), np.where(np.isnan(nxt), r, nxt)
    curvature = 0.5 * (prev + nxt) - r
    return np.stack([curvature * cz, curvature], axis=2)


def midday_shape(D: dict) -> np.ndarray:
    """(시각, 집합): 11시부터 15시의 S를 하루 합이 0이 되게 옮긴 값. 그 밖의 시각은 0이다."""
    h = pd.DatetimeIndex(D["hours"]).tz_convert(TZ)
    day_id = np.unique(_delivery_day(h), return_inverse=True)[1]
    S, cz = neighbour_shape(D)[:, :, 0], np.nan_to_num(D["Z"][:, :, 1])
    M = np.isfinite(S) & D["day"] & (cz >= COSZ_MIN) & np.isin(h.hour, PEAK_HOURS)[:, None]
    sum_s, sum_c = np.zeros((day_id.max() + 1, S.shape[1])), np.zeros((day_id.max() + 1, S.shape[1]))
    np.add.at(sum_s, day_id, np.where(M, S, 0.0))
    np.add.at(sum_c, day_id, np.where(M, cz, 0.0))
    ratio = np.where(sum_c > 0, sum_s / np.where(sum_c > 0, sum_c, 1.0), 0.0)[day_id]
    return np.where(M, S - cz * ratio, 0.0)


# 적합과 적용 --------------------------------------------------------------
def _rows(D: dict, y: np.ndarray, cost: np.ndarray):
    """학습 행(낮이고 비용이 있는 집합과 시각), 단위용량 잔차, 가중치."""
    m = D["day"] & (cost[:, None] > 0) & np.isfinite(y)
    if not m.any():
        raise ValueError("학습 행이 없다")
    C = np.broadcast_to(D["C"], y.shape)
    return m, ((y - D["B"]) / C)[m], (C * cost[:, None])[m]


def _weighted_median(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def fit(D: dict, y: np.ndarray, cost: np.ndarray, trees: int = TREES, params: dict = PARAMS) -> dict:
    """집합 실적 y (시각, 2)와 시각 비용 cost = SMP x k로 보정기를 맞춘다.

    theta는 가중 중앙값으로 닫힌 식으로 구하고, 트리는 그 몫을 뺀 잔차에 맞춘다. 목적은 정산 손실과 같은 가중 L1이다.
    """
    Z, shape = np.concatenate([D["Z"], neighbour_shape(D)], axis=2), midday_shape(D)
    m, r, w = _rows(D, y, cost)
    x = shape[m]
    use = np.abs(x) > 1e-12
    theta = _weighted_median(r[use] / x[use], w[use] * np.abs(x[use])) if use.sum() >= 50 else 0.0
    _, rest, _ = _rows(D, y - D["C"][None, :] * (shape * theta), cost)
    booster = lgb.LGBMRegressor(**params, n_estimators=int(trees)).fit(Z[m], rest, sample_weight=w).booster_
    return {"theta": theta, "booster": booster}


def apply(model: dict, D: dict) -> np.ndarray:
    """보정된 집합 예측 (시각, 2). 음수는 0으로 자르고 밤은 0이다."""
    Z = np.concatenate([D["Z"], neighbour_shape(D)], axis=2)
    h = model["booster"].predict(Z.reshape(-1, Z.shape[-1])).reshape(Z.shape[:-1])
    return np.where(D["day"], np.maximum(0.0, D["B"] + D["C"] * (h + midday_shape(D) * model["theta"])), 0.0)


def penalty(forecast: np.ndarray, y: np.ndarray, cost: np.ndarray) -> float:
    """정산 페널티 W."""
    return float((cost[:, None] * np.abs(forecast - y)).sum())


def choose_trees(train: tuple, valid: tuple, params: dict = PARAMS) -> int:
    """(D, y, cost) 두 벌로 트리 수를 고른다. 검증 W가 사실상 같으면 작은 수를 고른다."""
    table = {n: penalty(apply(fit(*train, n, params), valid[0]), *valid[1:]) for n in TREE_CHOICES}
    return min(n for n, w in table.items() if w <= min(table.values()) * (1 + 1e-6))
