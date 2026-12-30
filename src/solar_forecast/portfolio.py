"""발전소를 두 집합으로 나누는 혼합 정수계획(scipy의 HiGHS).

같은 기상 지점을 쓰는 발전소는 예보가 빗나가는 방향이 비슷하다. 지점마다 설비용량을 반씩 나누면
두 집합이 전체의 축소판이 되어, 한 집합에 같은 방향의 오차가 몰리지 않는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack

MIN_CAPACITY = 20_000.0  # 집합별 최소 설비용량(kW)
# 후보 이름: (먼저 맞추는 지점, 다음 지점, 허용 여유 kW). 최종 제출은 slack_1000이다.
CANDIDATES = {"slack_0": ("wb_station", "wa_station", 0.0), "slack_300": ("wb_station", "wa_station", 300.0),
              "slack_1000": ("wb_station", "wa_station", 1000.0), "slack_3000": ("wb_station", "wa_station", 3000.0),
              "swapped": ("wa_station", "wb_station", 0.0)}


def imbalance(comp: pd.Series, sites: pd.DataFrame, key: str) -> float:
    """지점마다 |G1 용량 - 지점 용량의 절반|을 더한 값(kW)."""
    s = sites.set_index("site_id")
    g1 = s.capacity_kw.where(comp.reindex(s.index).eq("G1"), 0.0)
    return float((g1.groupby(s[key]).sum() - s.capacity_kw.groupby(s[key]).sum() / 2).abs().sum())


def _station_rows(sites: pd.DataFrame, key: str):
    """지점별 용량 행렬과 목표값(지점 용량의 절반)."""
    codes, uniq = pd.factorize(sites[key], sort=True)
    cap = sites.capacity_kw.to_numpy(float)
    A = csr_matrix((cap, (codes, np.arange(len(sites)))), shape=(len(uniq), len(sites)))
    return A, np.bincount(codes, weights=cap) / 2


def balance(sites: pd.DataFrame, primary="wb_station", secondary="wa_station", slack=0.0, time_limit=120,
            current: pd.Series | None = None, min_capacity=MIN_CAPACITY) -> tuple[pd.Series, dict]:
    """(배정, 풀이 정보). 세 단계를 차례로 푼다.

    1) primary 지점 불균형 최소화, 2) 그 값에 slack을 허용하고 secondary 지점 불균형 최소화,
    3) current를 주면 두 불균형을 최솟값 + slack 안에 두고 바뀌는 발전소 수를 최소화.
    """
    sites = sites.sort_values("site_id").reset_index(drop=True)
    n, cap = len(sites), sites.capacity_kw.to_numpy(float)
    hi = cap.sum() - min_capacity
    Ap, hp = _station_rows(sites, primary)
    As, hs = _station_rows(sites, secondary)
    kp, ks = Ap.shape[0], As.shape[0]
    # 변수: 배정 x(n, 이진), primary 불균형(kp), secondary 불균형(ks), 전체 불균형(1)
    nv = n + kp + ks + 1

    def abs_constraints(Ab, h, off, k):
        Iu = csr_matrix((np.ones(k), (np.arange(k), off + np.arange(k))), shape=(k, nv))
        X = hstack([Ab, csr_matrix((k, nv - n))]).tocsr()
        return [LinearConstraint(X - Iu, -np.inf, h), LinearConstraint(X + Iu, h, np.inf)]

    total = csr_matrix(np.r_[cap, np.zeros(nv - n)])
    over = csr_matrix(np.r_[cap, np.zeros(kp + ks), -1.0])
    under = csr_matrix(np.r_[cap, np.zeros(kp + ks), 1.0])
    base = (abs_constraints(Ap, hp, n, kp) + abs_constraints(As, hs, n + kp, ks)
            + [LinearConstraint(total, min_capacity, hi),
               LinearConstraint(over, -np.inf, cap.sum() / 2), LinearConstraint(under, cap.sum() / 2, np.inf)])
    integrality = np.r_[np.ones(n), np.zeros(nv - n)]
    bounds = Bounds(np.zeros(nv), np.r_[np.ones(n), np.full(nv - n, np.inf)])
    options = {"time_limit": time_limit, "mip_rel_gap": 0.0, "disp": False}

    def solve(c, extra=()):
        r = milp(c, constraints=list(base) + list(extra), integrality=integrality, bounds=bounds, options=options)
        if r.x is None:
            raise RuntimeError(f"정수계획 해 없음: {r.message}")
        return r

    eps = 1e-4
    r1 = solve(np.r_[np.zeros(n), np.ones(kp), np.zeros(ks), eps])
    best_primary = float(r1.x[n:n + kp].sum())
    cap_p = LinearConstraint(csr_matrix(np.r_[np.zeros(n), np.ones(kp), np.zeros(ks + 1)]), -np.inf, best_primary + slack + 1e-6)
    r2 = solve(np.r_[np.zeros(n), np.zeros(kp), np.ones(ks), eps], [cap_p])
    best_secondary = float(r2.x[n + kp:n + kp + ks].sum())
    info = {"primary": best_primary, "secondary": best_secondary, "status": [r1.status, r2.status]}
    x = np.round(r2.x[:n]).astype(bool)
    if current is not None:
        z = sites.site_id.map(current).eq("G1").to_numpy()
        cap_s = LinearConstraint(csr_matrix(np.r_[np.zeros(n + kp), np.ones(ks), 0.0]), -np.inf, best_secondary + slack + 1e-6)
        # 전체 용량도 2단계 해만큼 반반에 가깝게 유지한다
        cap_v = LinearConstraint(csr_matrix(np.r_[np.zeros(nv - 1), 1.0]), -np.inf, float(r2.x[-1]) + 1.0)
        r3 = solve(np.r_[np.where(z, -1.0, 1.0), np.zeros(nv - n)], [cap_p, cap_s, cap_v])
        x = np.round(r3.x[:n]).astype(bool)
        info["status"].append(r3.status)
        info["changed"] = int((x != z).sum())
    if not min_capacity <= cap[x].sum() <= hi:
        raise RuntimeError("집합별 최소 설비용량 위반")
    return pd.Series(np.where(x, "G1", "G2"), index=sites.site_id), info


def select_candidate(change: dict[str, tuple[float, float, float]]) -> tuple[str | None, bool]:
    """검증 구간의 W 변화율(%)로 배정 후보를 고른다. 값은 (첫 전이, 둘째 전이, 전체 발전소).

    앞의 두 전이가 모두 0.3% 이하로만 나빠진 후보 가운데 평균이 가장 작은 것을 고르고, 채택 여부를 함께 돌려준다.
    """
    order = list(change)
    ok = [n for n in order if change[n][0] <= 0.3 and change[n][1] <= 0.3]
    if not ok:
        return None, False
    best = min(ok, key=lambda n: (float(np.mean(change[n][:2])), order.index(n)))
    return best, bool(change[best][2] < 0 and float(np.mean(change[best])) <= -0.1)
