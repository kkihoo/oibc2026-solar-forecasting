"""시간 규약. 시각 라벨은 한 시간 구간의 끝이고, 대상일 D의 예측은 D-1 17:00 KST까지 공개된 정보만 쓴다."""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = "Asia/Seoul"
PEAK_HOURS = (11, 12, 13, 14, 15)  # 페널티 가중 k = 3인 시간


def kst(x) -> pd.Timestamp:
    """시각 하나를 KST로 맞춘다."""
    x = pd.Timestamp(x)
    return x.tz_localize(TZ) if x.tz is None else x.tz_convert(TZ)


def hours_of(start, end) -> pd.DatetimeIndex:
    """start부터 end까지 1시간 간격 라벨."""
    return pd.date_range(kst(start), kst(end), freq="h").as_unit("us")


def delivery_date(ts) -> pd.Series:
    """라벨이 속한 대상일. 00:00 라벨은 전날 하루의 마지막 시간이다."""
    return (pd.Series(pd.to_datetime(ts)) - pd.Timedelta(hours=1)).dt.normalize()


def cutoff(ts) -> pd.Timestamp:
    """라벨 ts가 속한 대상일의 정보 마감 시각(전날 17:00 KST)."""
    return delivery_date([kst(ts)]).iloc[0] - pd.Timedelta(hours=7)


def hour_weight(ts) -> np.ndarray:
    """시간대 가중 k: 11시부터 15시 라벨이면 3, 그 밖은 1."""
    h = pd.DatetimeIndex(ts).hour
    return np.where((h >= PEAK_HOURS[0]) & (h <= PEAK_HOURS[-1]), 3, 1)
