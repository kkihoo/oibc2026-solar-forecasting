import numpy as np
import pandas as pd
import pytest

from solar_forecast import portfolio, scoring
from solar_forecast.clock import hour_weight, hours_of


def test_errors_cancel_only_inside_a_group():
    hours = hours_of("2025-06-01 12:00", "2025-06-01 12:00")
    error, w = np.array([[50.0, -40.0]]), np.array([100.0]) * hour_weight(hours)
    assert scoring.penalty_of_errors(error, w, np.array([True, True])) == 300 * 10
    assert scoring.penalty_of_errors(error, w, np.array([True, False])) == 300 * 90


def test_settlement_by_hand():
    r = scoring.settle(np.array([[10.0, 0.0], [5.0, 5.0]]), np.array([[8.0, 1.0], [5.0, 9.0]]), [100, 50], [3, 1])
    assert r["W"] == 300 * 3 + 50 * 4
    assert r["S"] == 100 * 9 + 50 * 14 - 0.1 * r["W"]


@pytest.fixture
def sites():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"site_id": [f"t{i:02d}" for i in range(30)], "capacity_kw": rng.uniform(80, 300, 30),
                         "wb_station": rng.integers(0, 6, 30), "wa_station": rng.integers(0, 4, 30)})


def test_balance_meets_capacity_and_minimises_changes(sites):
    low = 0.45 * sites.capacity_kw.sum()
    comp, info = portfolio.balance(sites, min_capacity=low, time_limit=30)
    assert portfolio.imbalance(comp, sites, "wb_station") == pytest.approx(info["primary"], abs=1e-3)
    assert sites.set_index("site_id").capacity_kw.groupby(comp).sum().min() >= low
    again, info = portfolio.balance(sites, min_capacity=low, time_limit=30, current=comp)
    assert info["changed"] == 0 and again.equals(comp)


def test_submission_check(sites):
    hours = hours_of("2025-06-01 01:00", "2025-06-02 00:00")
    cap = sites.set_index("site_id").capacity_kw
    comp = pd.DataFrame({"site_id": sites.site_id, "group": ["G1", "G2"] * 15})
    f = pd.DataFrame({"group": np.repeat(["G1", "G2"], 24), "ts": hours.append(hours), "forecast_kwh": 1.0})
    assert scoring.check_submission(comp, f, cap, hours, 1000.0) == []
    assert scoring.check_submission(comp, f.iloc[1:], cap, hours, 1000.0)
    assert scoring.check_submission(comp, f.assign(forecast_kwh=-1.0), cap, hours, 1000.0)
    assert scoring.check_submission(comp, f, cap, hours, cap.sum())
