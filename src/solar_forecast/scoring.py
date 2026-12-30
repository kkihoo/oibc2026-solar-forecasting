"""대회 정산식과 제출 형식 검사.

    W = 집합과 시각에 대한 합: SMP x k x |예측 - 실적|
    S = SMP x 실제 발전량의 합 - 0.10 x W
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .clock import TZ

PENALTY = 0.10
GROUPS = ("G1", "G2")


def settle(forecast: np.ndarray, actual: np.ndarray, smp: np.ndarray, k: np.ndarray) -> dict:
    """집합 단위 정산. forecast와 actual은 (시각, 2), smp와 k는 (시각,)."""
    smp, k = np.asarray(smp, float), np.asarray(k, float)
    w = smp * k
    err = np.abs(np.asarray(forecast, float) - np.asarray(actual, float))
    by_group = (w[:, None] * err).sum(0)
    penalty = float(by_group.sum())
    revenue = float((smp[:, None] * actual).sum())
    peak = k == 3
    return {"S": revenue - PENALTY * penalty, "revenue": revenue, "W": penalty,
            "W_G1": float(by_group[0]), "W_G2": float(by_group[1]), "abs_err": float(err.sum()),
            "W_peak_share": float((w[peak, None] * err[peak]).sum() / penalty) if penalty > 0 else float("nan")}


def group_mask(composition, site_ids) -> np.ndarray:
    """배정(site_id에서 G1 또는 G2)을 site_ids 순서의 G1 여부 벡터로 바꾼다."""
    s = pd.Series(composition).reindex(list(site_ids))
    if s.isna().any():
        raise ValueError(f"배정에 없는 발전소 {int(s.isna().sum())}개")
    bad = ~s.isin(GROUPS)
    if bad.any():
        raise ValueError(f"집합 이름 오류: {sorted(set(s[bad]))[:5]}")
    return (s == "G1").to_numpy()


def group_totals(per_site: np.ndarray, g1: np.ndarray) -> np.ndarray:
    """발전소별 값 (시각, 발전소)을 집합 합 (시각, 2)로 더한다."""
    g1 = np.asarray(g1, bool)
    return np.stack([per_site[:, g1].sum(1), per_site[:, ~g1].sum(1)], 1)


def penalty_of_errors(error: np.ndarray, w: np.ndarray, g1: np.ndarray) -> float:
    """발전소별 오차 (시각, 발전소)와 시각 가중 w = SMP x k로 계산한 W. 배정을 비교할 때 쓴다."""
    return float(w @ np.abs(group_totals(error, g1)).sum(1))


def check_submission(composition: pd.DataFrame, forecast: pd.DataFrame, capacity: pd.Series,
                     hours: pd.DatetimeIndex, min_capacity: float) -> list[str]:
    """제출 규칙 위반 목록. 비어 있으면 통과다."""
    errors = []
    if list(composition.columns) != ["site_id", "group"]:
        return [f"composition 열 이름 {list(composition.columns)}"]
    if list(forecast.columns) != ["group", "ts", "forecast_kwh"]:
        return [f"forecast 열 이름 {list(forecast.columns)}"]
    site, group = composition.site_id, composition.group
    if site.duplicated().any() or set(site) != set(capacity.index):
        errors.append("모든 발전소가 정확히 한 번씩 있어야 한다")
    if not (set(group) <= set(GROUPS) and set(forecast.group) <= set(GROUPS)):
        errors.append("집합 이름은 G1 또는 G2여야 한다")
    for g in GROUPS:
        total = float(capacity.reindex(site[group == g]).sum())
        if total < min_capacity:
            errors.append(f"{g} 설비용량 {total:,.1f} kW가 하한보다 작다")
    if not isinstance(forecast.ts.dtype, pd.DatetimeTZDtype):
        errors.append("ts에 시간대가 없다")
    else:
        want = pd.MultiIndex.from_product([GROUPS, pd.DatetimeIndex(hours).tz_convert(TZ).as_unit("us")])
        have = pd.MultiIndex.from_arrays([forecast.group, pd.DatetimeIndex(forecast.ts).tz_convert(TZ).as_unit("us")])
        if have.has_duplicates or len(have) != len(want) or not have.isin(want).all():
            errors.append("집합과 시각의 모든 조합이 정확히 한 번씩 있어야 한다")
    v = forecast.forecast_kwh.to_numpy(float)
    if not (np.isfinite(v).all() and (v >= 0).all()):
        errors.append("예측에 음수나 유한하지 않은 값이 있다")
    return errors
