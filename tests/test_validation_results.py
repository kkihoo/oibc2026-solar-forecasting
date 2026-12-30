from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from solar_forecast import blend, validation
from solar_forecast.clock import TZ, delivery_date, hours_of

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_information_deadline():
    noon, midnight = pd.Timestamp("2025-06-02 12:00", tz=TZ), pd.Timestamp("2025-06-03 00:00", tz=TZ)
    assert validation.allowed([noon, noon], [noon, noon], [10, 17]).all()
    assert not validation.allowed([noon], [noon + pd.Timedelta(days=1)], [10])[0]
    assert not validation.allowed([midnight], [midnight], [10])[0]    # 00시 행은 다음 날 발행분이다


def test_causality_check_catches_a_leak():
    hours = hours_of("2025-06-01 01:00", "2025-06-06 00:00")
    inputs = pd.DataFrame({"x": np.arange(len(hours), dtype=float)}, index=hours)
    published = pd.Series(delivery_date(hours).to_numpy(), index=hours).dt.tz_convert(TZ) - pd.Timedelta(hours=14)
    validation.check_causal(lambda f: f.x * 2, inputs, published, "2025-06-03")
    with pytest.raises(validation.LeakageError):
        validation.check_causal(lambda f: f.x + f.x.shift(-24), inputs, published, "2025-06-03")


def test_block_interval_contains_a_constant_change():
    ref = pd.Series(np.random.default_rng(0).uniform(1, 2, 60), index=pd.date_range("2025-01-01", periods=60))
    assert validation.block_ci(ref, 0.9 * ref) == pytest.approx((-10, -10))
    change, low, high = validation.pooled_change([(ref, 0.9 * ref)])
    assert low <= change + 1e-9 and change <= high + 1e-9


def test_result_files_agree():
    steps = pd.read_csv(RESULTS / "contribution_steps.csv")
    first, final = 6_429_683_603, 6_475_346_474  # 첫 제출과 최종 제출의 공식 점수
    assert steps.gain_krw.sum() == final - first
    weights = pd.read_csv(RESULTS / "ensemble_weights.csv").set_index("member").weight_pct / 100
    assert weights.to_dict() == pytest.approx(blend.effective_weights())
