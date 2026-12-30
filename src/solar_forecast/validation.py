"""시간 순서를 지키는 검증: 전진 검증 구간, 정보 마감 검사, 7일 블록 부트스트랩."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .clock import TZ, cutoff, delivery_date, kst

# 검증 구간(라벨 시작, 끝). 학습은 각 구간 첫 대상일의 정보 마감까지의 자료만 쓴다
FOLDS = {"F3": ("2022-06-01 01:00", "2023-06-01 00:00"),
         "F2": ("2023-06-01 01:00", "2024-06-01 00:00"),
         "F1": ("2024-06-01 01:00", "2025-06-01 00:00")}


class LeakageError(ValueError):
    """예측 시점 뒤의 정보가 섞였다."""


def issue_time(source_ts, rounds) -> pd.DatetimeIndex:
    """예보 행의 발행 시각: 행이 가리키는 달력 날짜의 전날, round시."""
    ts = pd.DatetimeIndex(source_ts).tz_convert(TZ)
    return ts.normalize() - pd.Timedelta(days=1) + pd.to_timedelta(np.asarray(rounds), unit="h")


def decision_time(ts) -> pd.DatetimeIndex:
    """라벨마다 예측을 확정해야 하는 시각: 대상일 전날 17:00."""
    return pd.DatetimeIndex(delivery_date(pd.DatetimeIndex(ts).tz_convert(TZ))) - pd.Timedelta(hours=7)


def allowed(ts, source_ts, rounds) -> np.ndarray:
    """라벨 ts를 예측할 때 예보 행 (source_ts, round)을 써도 되는지."""
    return np.asarray(issue_time(source_ts, rounds) <= decision_time(ts))


def training_mask(ts, fold: str) -> np.ndarray:
    """구간 fold를 검증할 때 학습에 쓸 수 있는 행."""
    return np.asarray(pd.DatetimeIndex(ts) <= cutoff(FOLDS[fold][0]))


def check_causal(forecast_with, inputs: pd.DataFrame, published: pd.Series, day, seed: int = 0) -> None:
    """day의 정보 마감 뒤에 공개된 입력을 난수로 바꿔도 그날까지의 예측이 그대로인지 확인한다.

    forecast_with(inputs)는 시각을 색인으로 둔 예측을 돌려주는 함수다. inputs의 정수 열(round)은 바꾸지 않는다.
    """
    day = kst(day)
    late = (published > day - pd.Timedelta(hours=7)).to_numpy()
    changed = inputs.copy()
    values = list(changed.select_dtypes("float").columns)
    changed.loc[late, values] = np.random.default_rng(seed).normal(size=(int(late.sum()), len(values)))
    a, b = forecast_with(inputs), forecast_with(changed)
    until = (delivery_date(a.index) <= day).to_numpy()
    if not np.array_equal(a[until].to_numpy(), b[until].to_numpy(), equal_nan=True):
        raise LeakageError(f"{day:%Y-%m-%d}까지의 예측이 뒤에 공개된 값에 따라 달라졌다")


def daily_loss(loss: np.ndarray, hours: pd.DatetimeIndex) -> pd.Series:
    """시각별 손실을 대상일로 더한다. 24시간이 아닌 날이 있으면 ValueError."""
    dd = delivery_date(hours)
    if not (dd.value_counts() == 24).all():
        raise ValueError("24시간이 아닌 대상일이 있다")
    return pd.Series(np.asarray(loss, float), index=hours).groupby(dd.to_numpy()).sum()


def block_ci(reference: pd.Series, candidate: pd.Series, block=7, n=2000, seed=0) -> tuple[float, float]:
    """W 변화율(%)의 95% 구간. 같은 날짜 블록을 기준과 후보에서 함께 다시 뽑는다."""
    if not reference.index.equals(candidate.index):
        raise ValueError("두 일별 손실의 날짜가 다르다")
    d = pd.DatetimeIndex(reference.index)
    if len(d) < block or ((d[1:] - d[:-1]) != pd.Timedelta(days=1)).any():
        raise ValueError("날짜가 하루 간격으로 이어지지 않거나 블록보다 짧다")
    j = np.c_[reference.to_numpy(float), candidate.to_numpy(float)]
    if not np.isfinite(j).all():
        raise ValueError("일별 손실에 결측이나 무한대가 있다")
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(j) / block))
    idx = (rng.integers(0, len(j) - block + 1, size=(n, nb))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(j)]
    base = j[idx, 0].sum(axis=1)
    if not (base > 0).all():
        raise ValueError("기준 손실의 합이 0 이하인 표본이 있다")
    r = 100 * (j[idx, 1].sum(axis=1) / base - 1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def pooled_change(pairs: list[tuple[pd.Series, pd.Series]]) -> tuple[float, float, float]:
    """여러 구간의 (기준, 후보) 일별 손실을 기준 합으로 나눠 이어 붙인 W 변화율(%)과 95% 구간."""
    ref = pd.concat([r / r.sum() for r, _ in pairs]).sort_index()
    cand = pd.concat([c / r.sum() for r, c in pairs]).sort_index()
    return (float(100 * (cand.sum() / ref.sum() - 1)), *block_ci(ref, cand))
