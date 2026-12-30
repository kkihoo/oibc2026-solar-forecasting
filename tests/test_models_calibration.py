import numpy as np
import pandas as pd
import pytest

from solar_forecast import blend, calibration
from solar_forecast.clock import hour_weight, hours_of
from solar_forecast.models import group_loss_gbm as gbm


def test_group_loss_lowers_group_error():
    rng = np.random.default_rng(0)
    T, n = 1500, 12
    t = np.repeat(np.arange(T), n)
    X = pd.DataFrame(rng.normal(size=(T * n, 4)), columns=list("abcd"))
    shock = -rng.exponential(0.3, T)[t] * (rng.random(T) < 0.3)[t]     # 묶음 전체가 한쪽으로 틀리는 충격
    cap = rng.uniform(50, 300, T * n)
    energy = cap * np.clip(0.5 + 0.2 * X.a + shock, 0, 1.2)
    params = {"n_estimators": 60, "learning_rate": 0.1, "num_leaves": 31, "min_child_samples": 50}
    error = {}
    for lam in (0.0, 0.5):
        model, init = gbm.fit(X, energy, cap, np.ones(T * n), np.zeros(T * n), t, lam=lam, params=params)
        error[lam] = np.abs(np.bincount(t, weights=gbm.predict(model, init, X, cap) - energy)).sum()
    assert error[0.5] < error[0.0]


def test_leaf_median_is_weighted():
    v = gbm.leaf_medians(np.array([0, 0, 0, 2]), np.array([3.0, 1.0, 2.0, 5.0]), np.array([1.0, 1.0, 5.0, 1.0]))
    assert v[0] == 2 and np.isnan(v[1]) and v[2] == 5


def test_site_network_learns_and_is_reproducible():
    pytest.importorskip("torch")
    from solar_forecast.models import site_network as net
    rng = np.random.default_rng(0)
    t = np.repeat(np.arange(60), 10)
    x = rng.normal(size=(600, 5)).astype(np.float32)
    cap = np.tile(rng.uniform(80, 300, 10), 60)
    energy = cap * np.clip(0.4 + 0.15 * x[:, 0], 0, 1)
    args = (x, energy, cap, np.ones(600), np.tile(np.arange(10) % 2, 60), t)
    one, two, untrained = (net.fit(*args, seed=0, epochs=e) for e in (12, 12, 0))
    p = net.predict([one], x, cap)
    assert np.array_equal(p, net.predict([two], x, cap))
    assert np.abs(p - energy).mean() < 0.5 * np.abs(net.predict([untrained], x, cap) - energy).mean()


@pytest.fixture
def group_data():
    rng = np.random.default_rng(0)
    hours = hours_of("2024-06-01 01:00", "2024-09-01 00:00")
    h = hours.hour.to_numpy()
    cosz = np.clip(np.sin((h - 5) / 15 * np.pi), 0, None) * ((h >= 6) & (h <= 19))
    day = np.repeat((cosz > 0)[:, None], 2, axis=1)
    C = np.array([20_000.0, 21_000.0])
    load = np.repeat((cosz * rng.uniform(0.3, 0.8, len(h)))[:, None], 2, axis=1)
    cloud = rng.uniform(0, 100, (len(h), 2, 4))
    D = {"hours": hours, "B": load * C, "C": C, "day": day, "Z": np.concatenate([load[..., None], np.repeat(cosz[:, None, None], 2, 1), cloud], 2)}
    y = np.where(day, np.maximum(0, D["B"] + C * (0.05 * (cloud[..., 0] > 60) + rng.normal(0, 0.01, day.shape))), 0)
    return D, y, 100.0 * hour_weight(hours)


def test_calibrator_reduces_penalty_and_keeps_night_zero(group_data):
    D, y, cost = group_data
    out = calibration.apply(calibration.fit(D, y, cost, trees=100), D)
    assert calibration.penalty(out, y, cost) < 0.8 * calibration.penalty(D["B"], y, cost)
    assert (out[~D["day"]] == 0).all() and (out >= 0).all()


def test_midday_term_keeps_the_daily_total(group_data):
    D, _, _ = group_data
    shape = calibration.midday_shape(D)
    days = np.arange(len(shape)) // 24
    assert np.abs(shape).max() > 0
    assert np.allclose(np.stack([np.bincount(days, shape[:, g]) for g in (0, 1)]), 0, atol=1e-12)


def test_dry_spell_counts_only_past_days():
    out = calibration.dry_spell(pd.Series([0.0, 0.0, 5.0, 0.0, np.nan, 0.0]))
    assert out.dry_days.tolist() == [0, 1, 2, 0, 1, 0]


def test_blend_weights_sum_to_one():
    w = blend.effective_weights()
    assert sum(w.values()) == pytest.approx(1) and w["site_network"] == pytest.approx(0.225)
