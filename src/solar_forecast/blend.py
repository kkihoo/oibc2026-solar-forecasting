"""발전소별 예측 8종의 가중 평균. 가중치는 과거 검증 구간에서 정한 값이다."""
from __future__ import annotations

import numpy as np

NETWORK_SHARE = 0.1  # grid_network의 몫
GROUP_WEIGHTS = {"analog": 0.05, "weather": 0.595, "group_loss": 0.105, "site_network": 0.25}
MEMBERS = {
    "analog_gbm": "LightGBM, 유사일 특징",
    "analog_extra": "LightGBM extra_trees, 유사일 특징",
    "weather_gbm": "LightGBM, 외부 기상 특징",
    "weather_extra": "LightGBM extra_trees, 외부 기상 특징",
    "weather_cat": "CatBoost, 외부 기상 특징",
    "group_loss": "집합 손실 LightGBM",
    "site_network": "발전소 신경망",
    "grid_network": "GFS 신경망 8개 평균",
}


def blend(p: dict[str, np.ndarray]) -> np.ndarray:
    """MEMBERS의 이름으로 받은 예측을 섞는다."""
    if set(p) != set(MEMBERS):
        raise ValueError(f"구성원이 다르다: {sorted(set(p) ^ set(MEMBERS))}")
    part = {
        "analog": 0.25 * p["analog_gbm"] + 0.75 * p["analog_extra"],
        "weather": 0.75 * (0.5 * p["weather_gbm"] + 0.5 * p["weather_extra"]) + 0.25 * p["weather_cat"],
        "group_loss": p["group_loss"],
        "site_network": p["site_network"],
    }
    mixed = sum(w * part[m] for m, w in GROUP_WEIGHTS.items())
    return (1 - NETWORK_SHARE) * mixed + NETWORK_SHARE * p["grid_network"]


def effective_weights() -> dict[str, float]:
    """구성원별 유효 가중치. 합은 1이다."""
    unit = np.eye(len(MEMBERS))
    return dict(zip(MEMBERS, blend({m: unit[i] for i, m in enumerate(MEMBERS)}).tolist()))
