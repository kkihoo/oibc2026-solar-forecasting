"""태양 위치와 맑은 하늘 일사.

태양 위치는 The Astronomical Almanac의 저정밀 공식(Michalsky, 1988, Solar Energy 40(3))을 쓴다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

J2000 = pd.Timestamp("2000-01-01 12:00", tz="UTC")


def sun_position(when: pd.DatetimeIndex, lat, lon) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """순간 시각의 태양 (고도, 북쪽 기준 방위각, 천정각 코사인). 각도 단위는 도, 대기 굴절은 넣지 않는다."""
    days = np.asarray((pd.DatetimeIndex(when).tz_convert("UTC") - J2000) / pd.Timedelta(days=1), float)
    mean_longitude = 280.460 + 0.9856474 * days
    anomaly = np.radians(357.528 + 0.9856003 * days)
    ecliptic = np.radians(mean_longitude + 1.915 * np.sin(anomaly) + 0.020 * np.sin(2 * anomaly))
    tilt = np.radians(23.439 - 4e-7 * days)
    ascension = np.arctan2(np.cos(tilt) * np.sin(ecliptic), np.cos(ecliptic))
    declination = np.arcsin(np.sin(tilt) * np.sin(ecliptic))
    sidereal = np.radians(15.0 * (18.697374558 + 24.06570982441908 * days) + np.asarray(lon, float))
    hour_angle = sidereal - ascension
    phi = np.radians(np.asarray(lat, float))
    # 지평 좌표계의 동, 북, 위 성분
    east = -np.cos(declination) * np.sin(hour_angle)
    north = np.sin(declination) * np.cos(phi) - np.cos(declination) * np.sin(phi) * np.cos(hour_angle)
    up = np.sin(declination) * np.sin(phi) + np.cos(declination) * np.cos(phi) * np.cos(hour_angle)
    up = np.clip(up, -1.0, 1.0)
    return np.degrees(np.arcsin(up)), np.degrees(np.arctan2(east, north)) % 360.0, up


def interval_sun(ts: pd.DatetimeIndex, lat, lon) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """시간 라벨(구간의 끝)마다 구간 중앙의 태양 위치를 준다."""
    return sun_position(pd.DatetimeIndex(ts) - pd.Timedelta(minutes=30), lat, lon)


def clear_sky_ghi(cosz, day_of_year) -> np.ndarray:
    """맑은 하늘 수평면 일사(W/m2): Haurwitz 식에 지구와 태양의 거리 보정을 곱한다."""
    cosz = np.asarray(cosz, float)
    ghi = np.where(cosz > 0, 1098 * cosz * np.exp(-0.057 / np.maximum(cosz, 1e-3)), 0.0)
    return ghi * (1 + 0.033 * np.cos(2 * np.pi * np.asarray(day_of_year, float) / 365))
