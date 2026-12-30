"""집합 합계 오차를 손실에 넣은 LightGBM.

    손실 = 시각별 k x [(1 - lam) x 발전소 |오차|의 합 + lam x |집합 오차의 합|]

점수는 집합 합계의 오차로 매겨지므로, 발전소마다 따로 맞추는 대신 합쳤을 때 남는 오차도 함께 줄인다.
트리 구조는 부호 기울기로 정하고, 잎 값은 트리마다 이 손실의 최솟값(가중 중앙값)으로 다시 계산한다.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

PARAMS = dict(n_estimators=1800, learning_rate=0.03, num_leaves=127, min_child_samples=200, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
GROUP_SHARE = 0.5


def weighted_median(y: np.ndarray, w: np.ndarray) -> float:
    """가중 누적이 절반에 닿는 첫 값."""
    o = np.argsort(y, kind="stable")
    c = np.cumsum(w[o])
    return float(y[o][np.searchsorted(c, 0.5 * c[-1])])


def leaf_medians(leaf: np.ndarray, value: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """잎마다 가중 중앙값. 반환 길이는 가장 큰 잎 번호 + 1이고, 빈 잎은 결측이다."""
    o = np.lexsort((value, leaf))
    lf, b, w = leaf[o], value[o], weight[o]
    start = np.r_[0, np.flatnonzero(np.diff(lf)) + 1]
    cw = np.cumsum(w)
    within = cw - np.repeat(cw[start] - w[start], np.diff(np.r_[start, len(lf)]))
    hit = np.flatnonzero(within >= 0.5 * np.bincount(lf, weights=w)[lf])
    first = hit[np.r_[True, lf[hit][1:] != lf[hit][:-1]]]
    out = np.full(int(lf.max()) + 1, np.nan)
    out[lf[first]] = b[first]
    return out


class GroupL1:
    """발전소 손실과 집합 손실을 섞은 목적함수와 잎 값 재계산.

    y는 이용률, c는 설비용량, k는 시간대 가중, block은 (집합, 시각) 묶음 번호다.
    """

    def __init__(self, y, c, k, block, lam: float, lr: float, init: float, X: np.ndarray):
        self.y, self.c, self.k, self.block = y, c, k, block
        self.w, self.lam, self.lr = k * c, lam, lr
        self.score = np.full(len(y), init, dtype=np.float64)  # LightGBM 내부 점수는 잎을 고치기 전 값이라 따로 관리한다
        self.X = X

    def _block_error(self, e):
        return np.bincount(self.block, weights=self.c * e)

    def gradient(self):
        e = self.score - self.y
        g = (1 - self.lam) * np.sign(e)
        if self.lam > 0:
            g = g + self.lam * np.sign(self._block_error(e))[self.block]
        return self.w * g, self.w.copy()

    def renew(self, booster: lgb.Booster, tree: int) -> None:
        """방금 만든 트리의 잎 값을 손실 최솟값 x 학습률로 바꾼다."""
        leaf = booster.predict(self.X, start_iteration=tree, num_iteration=1, pred_leaf=True).ravel().astype(np.int64)
        e = self.score - self.y
        leaves, values, weights = [leaf], [-e], [(1 - self.lam) * self.w]
        if self.lam > 0:
            E = self._block_error(e)
            L = int(leaf.max()) + 1
            u, inv = np.unique(self.block * L + leaf, return_inverse=True)
            C = np.bincount(inv, weights=self.c)
            k = np.bincount(inv, weights=self.k) / np.bincount(inv)
            leaves.append(u % L), values.append(-E[u // L] / C), weights.append(self.lam * k * C)
        v = leaf_medians(np.concatenate(leaves), np.concatenate(values), np.concatenate(weights))
        if not np.isfinite(v[np.unique(leaf)]).all():
            raise FloatingPointError(f"트리 {tree}: 잎 값 재계산 실패")
        for j in np.unique(leaf):
            booster.set_leaf_output(tree, int(j), float(self.lr * v[j]))
        self.score += self.lr * v[leaf]

    def loss(self) -> tuple[float, float]:
        """현재 점수의 (발전소 손실, 집합 손실)."""
        e = self.score - self.y
        k = np.bincount(self.block, weights=self.k) / np.bincount(self.block)
        return float(np.sum(self.w * np.abs(e))), float(np.sum(k * np.abs(self._block_error(e))))


def fit(X: pd.DataFrame, energy, capacity, k, group, ts, lam: float = GROUP_SHARE, params: dict | None = None) -> tuple[lgb.Booster, float]:
    """(모델, 초깃값)을 학습한다. 목표는 이용률을 0에서 1.2 사이로 자른 값이다. 예측에는 초깃값을 더해야 한다."""
    params = {**PARAMS, **(params or {})}
    c, k = np.asarray(capacity, np.float64), np.asarray(k, np.float64)
    y = np.clip(np.asarray(energy, np.float64) / c, 0, 1.2)
    if not np.isfinite(y).all():
        raise ValueError("학습 목표에 결측이나 무한대가 있다")
    M = np.ascontiguousarray(X.to_numpy(np.float32))
    block = pd.MultiIndex.from_arrays([np.asarray(group), np.asarray(ts)]).factorize()[0].astype(np.int64)
    init = weighted_median(y, k * c)
    state = GroupL1(y, c, k, block, float(lam), float(params["learning_rate"]), init, M)
    rounds = int(params.pop("n_estimators"))
    data = lgb.Dataset(M, label=y, weight=k * c, init_score=np.full(len(y), init), feature_name=list(X.columns), free_raw_data=False)
    # lgb.train은 params를 deepcopy한다. 메서드를 그대로 넘기면 점수가 갱신되지 않는 복사본에 묶인다
    model = lgb.train({**params, "objective": lambda preds, d: state.gradient(), "num_threads": 0}, data, num_boost_round=rounds,
                      callbacks=[lambda env: state.renew(env.model, env.iteration)])
    drift = float(np.abs(model.predict(M) + init - state.score).max())
    if drift > 1e-4:
        raise FloatingPointError(f"모델 예측과 관리 점수의 차이 {drift}")
    return model, init


def predict(model: lgb.Booster, init: float, X: pd.DataFrame, capacity) -> np.ndarray:
    """발전량(kWh) 예측."""
    if list(X.columns) != model.feature_name():
        raise ValueError("특징 순서가 학습 때와 다르다")
    return np.clip(model.predict(X.to_numpy(np.float32)) + init, 0, None) * np.asarray(capacity, float)
