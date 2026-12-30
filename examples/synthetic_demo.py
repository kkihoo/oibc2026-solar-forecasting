"""대회 데이터 없이 전체 흐름을 한 번 돌려 보는 예제.

가상의 발전소 40곳과 날씨를 난수로 만들고, 집합 배정(MILP), 집합 손실 학습, 집합 보정, 정산을 차례로 실행한다.
출력 값은 합성 데이터의 결과이며 대회 성적과 관계없다.
"""
import numpy as np
import pandas as pd

from solar_forecast import calibration, portfolio, scoring
from solar_forecast.clock import delivery_date, hour_weight, hours_of
from solar_forecast.models import group_loss_gbm
from solar_forecast.solar import interval_sun

N_SITES, TREES = 40, 150
SPLIT = ("2025-05-01", "2025-07-01")  # 학습 | 보정기 적합 | 테스트


def make_world(seed: int = 0):
    """발전소 표, 시각, 지점별 예보, 실제 발전량(시각, 발전소)."""
    rng = np.random.default_rng(seed)
    wb = rng.integers(0, 8, N_SITES)                       # 제공사 wb의 지점
    sites = pd.DataFrame({"site_id": [f"demo{i:02d}" for i in range(N_SITES)], "capacity_kw": rng.uniform(80, 300, N_SITES),
                          "lat": 34.5 + 0.4 * wb, "lon": 127.0 + 0.2 * (wb % 4), "wb_station": wb, "wa_station": wb // 2})
    hours = hours_of("2025-02-01 01:00", "2025-09-01 00:00")
    day = pd.factorize(delivery_date(hours))[0]
    level = rng.beta(0.8, 1.0, (day.max() + 1, 1)) + rng.normal(0, 0.2, (day.max() + 1, 8))    # 전국 공통 + 지점 차이
    cloud = np.clip(level[day] + rng.normal(0, 0.08, (len(hours), 8)), 0, 1)
    # 예보 오차도 전국 공통 성분과 지점 성분을 함께 가진다
    miss = rng.normal(0.03, 0.12, (day.max() + 1, 1)) + rng.normal(0, 0.12, (day.max() + 1, 8))
    seen = np.clip(cloud + miss[day] + rng.normal(0, 0.05, cloud.shape), 0, 1)

    def table(provider, rounds, values):
        n = values.shape[1]
        return pd.concat([pd.DataFrame({f"{provider}_station": np.tile(np.arange(n), len(hours)), "round": r, "ts": np.repeat(hours, n),
                                        f"{provider}_cloud": 100 * np.clip(values + rng.normal(0, 0.03, values.shape), 0, 1).ravel()})
                          for r in rounds], ignore_index=True)
    wb_table = table("wb", (10, 17), seen)
    wb_table["wb_uv_idx"] = 10 - 0.08 * wb_table.wb_cloud
    wa_table = table("wa", (17,), (seen[:, ::2] + seen[:, 1::2]) / 2)

    cosz = np.stack([interval_sun(hours, la, lo)[2] for la, lo in zip(sites.lat, sites.lon)], axis=1).clip(0)
    energy = sites.capacity_kw.to_numpy() * 0.9 * cosz * (1 - 0.75 * cloud[:, wb] ** 2) * rng.normal(1, 0.04, (len(hours), N_SITES))
    return sites, hours, wa_table, wb_table, np.clip(energy, 0, None)


def main() -> dict[str, float]:
    sites, hours, wa, wb, energy = make_world()
    cost = np.random.default_rng(1).uniform(90, 150, len(hours)) * hour_weight(hours)

    # 1. 집합 배정: 지역으로 나눈 배정과 지점마다 용량을 반씩 나눈 배정
    cap = sites.set_index("site_id").capacity_kw
    regional = pd.Series(np.where(sites.wb_station < 4, "G1", "G2"), index=sites.site_id)
    balanced, info = portfolio.balance(sites, min_capacity=0.45 * cap.sum(), time_limit=20)
    print(f"지점 불균형: 지역 배정 {portfolio.imbalance(regional, sites, 'wb_station'):,.0f} kW, "
          f"MILP 배정 {portfolio.imbalance(balanced, sites, 'wb_station'):,.0f} kW")

    # 2. 발전소별 예측: 집합 손실 비중 0과 0.5
    rows = pd.MultiIndex.from_product([sites.site_id, hours], names=["site_id", "ts"]).to_frame(index=False).merge(sites, on="site_id")
    rows["energy"] = energy.T.ravel()
    rows["elev"], _, rows["cosz"] = interval_sun(pd.DatetimeIndex(rows.ts), rows.lat.to_numpy(), rows.lon.to_numpy())
    early, late = (wb[wb["round"] == r].drop(columns=["round", "wb_uv_idx"]) for r in (10, 17))
    rows = (rows.merge(late, on=["wb_station", "ts"]).merge(early, on=["wb_station", "ts"], suffixes=("", "_early"))
                .merge(wa.drop(columns="round"), on=["wa_station", "ts"]))
    sun, train = rows.elev > 0, rows.ts <= pd.Timestamp(SPLIT[0], tz="Asia/Seoul")
    inputs, d = rows[["cosz", "wb_cloud", "wb_cloud_early", "wa_cloud", "lat"]], rows[sun & train]
    forecast = {}
    for lam in (0.0, 0.5):
        model, init = group_loss_gbm.fit(inputs[sun & train], d.energy, d.capacity_kw, hour_weight(d.ts), d.site_id.map(balanced), d.ts,
                                         lam=lam, params={"n_estimators": TREES, "learning_rate": 0.08, "num_leaves": 31})
        kwh = np.where(sun, group_loss_gbm.predict(model, init, inputs, rows.capacity_kw), 0.0)
        forecast[lam] = rows[["site_id", "ts"]].assign(kwh=kwh)

    # 3. 집합 보정: 학습에 쓰지 않은 두 달로 맞추고, 그다음 기간에 적용
    truth = scoring.group_totals(energy, scoring.group_mask(balanced, sites.site_id))
    D = calibration.group_inputs(forecast[0.5], sites, balanced, calibration.station_weather(wa, wb), hours)
    fit = np.asarray((hours > pd.Timestamp(SPLIT[0], tz="Asia/Seoul")) & (hours <= pd.Timestamp(SPLIT[1], tz="Asia/Seoul")))
    calibrator = calibration.fit(D, truth, np.where(fit, cost, 0.0))
    calibrated = calibration.apply(calibrator, D)

    # 4. 정산: 테스트 기간의 페널티 W
    test = np.asarray(hours > pd.Timestamp(SPLIT[1], tz="Asia/Seoul"))
    matrix = lambda f: f.kwh.to_numpy().reshape(len(sites), len(hours)).T
    w = {name: scoring.penalty_of_errors((matrix(forecast[lam]) - energy)[test], cost[test], scoring.group_mask(comp, sites.site_id))
         for name, comp, lam in (("지역 배정, 발전소 손실", regional, 0.0), ("MILP 배정, 발전소 손실", balanced, 0.0),
                                 ("MILP 배정, 집합 손실", balanced, 0.5))}
    w["MILP 배정, 집합 손실, 보정"] = calibration.penalty(calibrated[test], truth[test], cost[test])
    first = next(iter(w.values()))
    for name, value in w.items():
        print(f"{name:<24} W {value / 1e6:7.2f}백만 원 ({100 * value / first:5.1f})")

    out = pd.DataFrame({"group": np.repeat(["G1", "G2"], len(hours)), "ts": hours.append(hours), "forecast_kwh": calibrated.T.ravel()})
    errors = scoring.check_submission(balanced.rename("group").reset_index(), out, cap, hours, 0.45 * cap.sum())
    print("제출 형식:", "통과" if not errors else errors)
    return w


if __name__ == "__main__":
    main()
