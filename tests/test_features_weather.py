import numpy as np
import pandas as pd
import pytest

from solar_forecast import analog_days, features
from solar_forecast.clock import TZ, delivery_date, hours_of
from solar_forecast.solar import sun_position
from solar_forecast.weather import aifs_substitution as aifs
from solar_forecast.weather import gfs


def test_sun_position_matches_published_example():
    # NREL SPA 보고서의 예: 굴절 전 고도 39.872046도, 방위각 194.34024도
    elev, azim, _ = sun_position(pd.DatetimeIndex(["2003-10-17 19:30:30"], tz="UTC"), 39.742476, -105.1786)
    assert elev[0] == pytest.approx(39.872, abs=0.01) and azim[0] == pytest.approx(194.340, abs=0.01)


def test_time_context_never_mixes_issues():
    # 예보 값을 대상일 번호로 두면, 같은 발행분에서 나온 특징은 모두 그 행의 번호와 같아야 한다
    f = pd.MultiIndex.from_product([["a", "b"], [10, 17], hours_of("2025-02-27 01:00", "2025-03-03 00:00")],
                                   names=["wb_station", "round", "ts"]).to_frame(index=False)
    f["v"] = delivery_date(f.ts).dt.day_of_year.astype(float)
    out = features.add_temporal(f, "wb_station", ["v"])
    made = out[[f"v_{s}" for s in features.SHIFTS]]
    assert made.notna().to_numpy().mean() > 0.9
    assert (made.isna() | made.eq(out.v, axis=0)).all().all()


def test_analog_features_ignore_same_year_and_future():
    rng = np.random.default_rng(0)
    hours = hours_of("2021-01-01 01:00", "2024-01-01 00:00")
    day = delivery_date(hours)
    cloud = pd.Series(rng.uniform(0, 100, day.nunique()), index=day.unique()).reindex(day).to_numpy()
    wb = pd.DataFrame({"wb_station": "a", "round": 17, "ts": hours, "wb_cloud": cloud, "wb_uv_idx": 10 - cloud / 10, "wb_precip_prob": cloud / 2})
    sites = pd.DataFrame({"site_id": ["s"], "capacity_kw": 100.0, "wb_station": "a"})
    gen = pd.DataFrame({"site_id": "s", "ts": hours, "energy": 100 - cloud})
    cut = pd.Timestamp("2022-12-31 17:00", tz=TZ)
    V = analog_days.day_vectors(wb)
    run = lambda g: analog_days.analog_features(V, analog_days.station_targets(g, sites, cut), cut, V.index)
    base = run(gen)
    year = np.asarray([d.year for _, d in base.index])
    late = run(gen.assign(energy=gen.energy.where(gen.ts <= cut, 0.0)))
    pd.testing.assert_frame_equal(base, late)
    own = run(gen.assign(energy=gen.energy.where(delivery_date(gen.ts).dt.year != 2022, 0.0)))
    pd.testing.assert_frame_equal(base[year == 2022], own[year == 2022])
    assert np.nanmean(np.abs(base["med_12"][year == 2023] - (1 - cloud[11::24][-365:] / 100))) < 0.05


def test_gfs_hourly_values_and_late_files():
    rng = np.random.default_rng(0)
    true = {h: rng.uniform(0, 900, (2, 3)) for h in range(19, 36)}
    average = np.array([np.mean([true[h] for h in range(gfs.block_start(s) + 1, s + 1)], axis=0) for s in gfs.STEPS])
    ok = np.ones(len(gfs.STEPS), bool)
    assert np.allclose(gfs.hourly(average, ok), [true[h] for h in gfs.STEPS[1:]])
    ok[gfs.STEPS.index(23)] = False
    lost = np.isnan(gfs.hourly(average, ok)).all(axis=(1, 2))
    assert [gfs.STEPS[1:][i] for i in np.flatnonzero(lost)] == [23, 24]
    run = pd.Timestamp("2025-05-31")
    assert gfs.published_in_time(["2025-05-31T08:00:00Z", "2025-05-31T08:00:01Z", ""], run).tolist() == [True, False, False]
    assert gfs.labels_of(run)[0] == pd.Timestamp("2025-06-01 06:00", tz=TZ)


def test_aifs_moves_window_totals_halfway():
    rng = np.random.default_rng(0)
    H, E = rng.uniform(10, 800, (15, 33, 41)), rng.uniform(0, 3000, (3, 33, 41))
    S = aifs.substitute(H, E, 0.5)
    for w, ix in enumerate(aifs.WINDOWS):
        assert np.allclose(S[ix].sum(0), 0.5 * H[ix].sum(0) + 0.5 * E[w])
