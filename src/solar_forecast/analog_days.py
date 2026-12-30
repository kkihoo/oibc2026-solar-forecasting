"""유사일 특징: 예보가 닮은 과거 날의 실제 발전량.

지점마다 대상일 08시부터 18시의 운량, 자외선 지수, 강수 확률 예보(33차원)로 가까운 과거 5일을 찾아
같은 시각 평균 이용률의 중앙값과 사분위 범위를 특징으로 쓴다. 실적은 학습 구간(cut 이전)만 쓴다.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .clock import delivery_date, kst

COLUMNS = ["analog_med", "analog_iqr", "analog_dist", "analog_pooled"]
VARIABLES, HOURS = ("wb_cloud", "wb_uv_idx", "wb_precip_prob"), tuple(range(8, 19))
K, SEASON_DAYS, MIN_DAYS = 5, 30, 3
_MED, _IQR = [f"med_{h}" for h in range(24)], [f"iqr_{h}" for h in range(24)]


def day_vectors(wb: pd.DataFrame) -> pd.DataFrame:
    """(지점, 대상일)마다 17시 발행 예보를 33열로 펼친다."""
    f = wb.loc[(wb["round"] == 17) & wb.ts.dt.hour.isin(HOURS), ["wb_station", "ts", *VARIABLES]]
    f = f.assign(dd=delivery_date(f.ts).to_numpy(), h=f.ts.dt.hour.to_numpy())
    V = f.pivot_table(index=["wb_station", "dd"], columns="h", values=list(VARIABLES), aggfunc="first", dropna=False)
    return V.reindex(columns=pd.MultiIndex.from_product([VARIABLES, HOURS])).astype("float64")


def station_targets(gen: pd.DataFrame, sites: pd.DataFrame, cut) -> pd.DataFrame:
    """(지점, 대상일) x 24시: cut 이전 실적의 지점 평균 이용률."""
    g = gen.loc[gen.ts <= kst(cut), ["site_id", "ts", "energy"]].merge(
        sites[["site_id", "capacity_kw", "wb_station"]], on="site_id", validate="many_to_one")
    g = g.assign(cf=(g.energy / g.capacity_kw).clip(0, 1.2), dd=delivery_date(g.ts).to_numpy(), h=g.ts.dt.hour.to_numpy())
    return g.groupby(["wb_station", "dd", "h"]).cf.mean().unstack("h").reindex(columns=range(24))


def nearest_days(V: pd.DataFrame, T: pd.DataFrame, cut, queries: pd.MultiIndex, k: int = K, season_days: int = SEASON_DAYS) -> pd.DataFrame:
    """질의 (지점, 대상일)마다 가까운 k일의 시각별 중앙값, 사분위 범위, 평균 거리.

    학습 구간의 질의는 같은 연도를 후보에서 뺀다. 자기 해의 실적이 특징으로 새어 드는 것을 막기 위해서다.
    """
    cut_day = delivery_date([kst(cut)]).iloc[0]
    last_full = cut_day - pd.Timedelta(days=1)
    train = V.index.get_level_values("dd") <= cut_day
    mu = np.nanmean(V.to_numpy()[train], axis=0)
    sd = np.nanstd(V.to_numpy()[train], axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    out = []
    for station, Vq in pd.DataFrame(index=queries).groupby(level=0):
        if station not in V.index.get_level_values(0) or station not in T.index.get_level_values(0):
            continue
        Vs = V.loc[station]
        cand = Vs.index[Vs.index <= last_full].intersection(T.loc[station].index)
        cand = cand[np.isfinite(Vs.loc[cand].to_numpy()).any(axis=1)]
        if len(cand) == 0:
            continue
        qd = Vq.index.get_level_values(1)
        Q = np.nan_to_num((Vs.reindex(qd).to_numpy() - mu) / sd)
        C = np.nan_to_num((Vs.loc[cand].to_numpy() - mu) / sd)
        D2 = (Q ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2 * Q @ C.T
        gap = np.abs(qd.day_of_year.to_numpy()[:, None] - cand.day_of_year.to_numpy()[None, :])
        ok = np.minimum(gap, 365 - gap) <= season_days
        same_year = qd.year.to_numpy()[:, None] == cand.year.to_numpy()[None, :]
        ok &= ~(np.asarray(qd <= cut_day)[:, None] & same_year)
        ok &= np.isfinite(Vs.reindex(qd).to_numpy()).any(axis=1)[:, None]
        D2 = np.where(ok, np.maximum(D2, 0.0), np.inf)
        n_near = min(k, D2.shape[1])
        idx = np.argpartition(D2, n_near - 1, axis=1)[:, :n_near]
        dk = np.take_along_axis(D2, idx, axis=1)
        good = np.isfinite(dk)
        G = np.where(good[:, :, None], T.loc[station].loc[cand].to_numpy()[idx], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # 모두 결측인 시각은 결측으로 둔다
            med = np.nanmedian(G, axis=1)
            iqr = np.nanpercentile(G, 75, axis=1) - np.nanpercentile(G, 25, axis=1)
            dist = np.nanmean(np.where(good, np.sqrt(dk), np.nan), axis=1) / np.sqrt(Q.shape[1])
        n = np.isfinite(G).sum(axis=1)
        med[n < MIN_DAYS], iqr[n < MIN_DAYS] = np.nan, np.nan
        dist[good.sum(axis=1) < MIN_DAYS] = np.nan
        index = pd.MultiIndex.from_arrays([[station] * len(qd), qd], names=["wb_station", "dd"])
        out.append(pd.DataFrame(np.c_[med, iqr, dist], index=index, columns=_MED + _IQR + ["dist"]))
    return pd.concat(out) if out else pd.DataFrame(columns=_MED + _IQR + ["dist"])


def analog_features(V: pd.DataFrame, T: pd.DataFrame, cut, queries: pd.MultiIndex) -> pd.DataFrame:
    """지점 유사일 특징. 지점 이력이 짧아 비는 칸은 전 지점 평균으로 만든 특징으로 채우고 fb_h에 표시한다."""
    everywhere = T.groupby(level="dd").mean()
    pooled = pd.concat({s: everywhere for s in V.index.get_level_values(0).unique()}, names=["wb_station", "dd"])
    F, P = nearest_days(V, T, cut, queries), nearest_days(V, pooled, cut, queries)
    idx = P.index.union(F.index)
    F, P = F.reindex(idx), P.reindex(idx)
    out = F.copy()
    for h in range(24):
        fill = F[f"med_{h}"].isna() & P[f"med_{h}"].notna()
        out[f"med_{h}"] = F[f"med_{h}"].where(~fill, P[f"med_{h}"])
        out[f"iqr_{h}"] = F[f"iqr_{h}"].where(~fill, P[f"iqr_{h}"])
        out[f"fb_{h}"] = fill.astype(float)
    out["dist"] = F["dist"].where(F["dist"].notna(), P["dist"])
    return out


def attach(x: pd.DataFrame, F: pd.DataFrame) -> pd.DataFrame:
    """행(wb_station, ts)에 유사일 특징 4열을 붙인다. 찾지 못한 행은 결측이다."""
    rows = F.index.get_indexer(pd.MultiIndex.from_arrays([x.wb_station.to_numpy(), delivery_date(x.ts).to_numpy()]))
    have, h = rows >= 0, x.ts.dt.hour.to_numpy()
    a = np.full((len(x), 4), np.nan)
    for j, cols in ((0, _MED), (1, _IQR), (3, [f"fb_{i}" for i in range(24)])):
        a[have, j] = F[cols].to_numpy()[rows[have], h[have]]
    a[have, 2] = F["dist"].to_numpy()[rows[have]]
    return x.assign(**{c: a[:, j].astype(np.float32) for j, c in enumerate(COLUMNS)})
