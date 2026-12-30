"""발전소 신경망: 주기 임베딩과 머리(head) 4개를 둔 MLP를 발전소 손실과 집합 손실로 학습한다.

학습은 세 구간이다. 발전소 손실만 3 epoch, 집합 손실 비중 0.5로 9 epoch, 비중 0.75로 학습률을 낮추며 12 epoch.
시드 3개의 평균을 쓴다.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HEADS, HIDDEN, DROPOUT = 4, (256, 256, 128), 0.1
LEARNING_RATE, WEIGHT_DECAY, GRAD_CLIP = 1e-3, 1e-5, 1.0
TIMES_PER_BATCH = 8
SEEDS = (0, 1, 2)
WARMUP, STAGE1, TOTAL = 3, 12, 24   # epoch 경계


class Scaler:
    """학습 행으로만 구한 평균과 표준편차. 결측은 평균으로 채우고 결측 표시를 따로 준다."""

    def fit(self, x: np.ndarray, chunk: int = 8192) -> "Scaler":
        n, total = np.zeros(x.shape[1], np.int64), np.zeros(x.shape[1], np.float64)
        for start in range(0, len(x), chunk):
            a = np.asarray(x[start:start + chunk], dtype=np.float64)
            if np.isinf(a).any():
                raise ValueError("특징에 무한대가 있다")
            n += np.isfinite(a).sum(0)
            total += np.nansum(a, axis=0)
        self.mean = np.divide(total, n, out=np.zeros_like(total), where=n > 0)
        ss = np.zeros_like(total)
        for start in range(0, len(x), chunk):
            a = np.asarray(x[start:start + chunk], dtype=np.float64) - self.mean
            ss += np.nansum(a * a, axis=0)
        self.scale = np.sqrt(np.divide(ss, n, out=np.zeros_like(ss), where=n > 0))
        self.scale[(n == 0) | (self.scale < 1e-6)] = 1.0
        return self

    def transform(self, x: np.ndarray, device) -> tuple[torch.Tensor, torch.Tensor]:
        a = np.asarray(x, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != len(self.mean) or np.isinf(a).any():
            raise ValueError("특징 배열이 학습 때와 맞지 않는다")
        missing = np.isnan(a)
        z = (np.where(missing, self.mean, a) - self.mean) / self.scale
        return (torch.as_tensor(np.clip(z, -5, 5).astype(np.float32), device=device),
                torch.as_tensor(missing.astype(np.float32), device=device))


class HeadLinear(nn.Module):
    """가중치 행렬 하나를 공유하고 머리마다 입출력 배율과 편향만 다르게 두는 선형층(BatchEnsemble)."""

    def __init__(self, d_in: int, d_out: int, heads: int = HEADS):
        super().__init__()
        self.shared = nn.Linear(d_in, d_out, bias=False)
        self.r = nn.Parameter(torch.randint(0, 2, (heads, d_in)).float() * 2 - 1)
        self.s = nn.Parameter(torch.randint(0, 2, (heads, d_out)).float() * 2 - 1)
        self.bias = nn.Parameter(torch.zeros(heads, d_out))

    def forward(self, x):
        if x.ndim == 2:
            x = x[:, None, :]
        return self.shared(x * self.r) * self.s + self.bias


class SiteNetwork(nn.Module):
    """특징마다 사인과 코사인 임베딩을 만들고 결측 표시와 함께 MLP에 넣는다. 출력은 머리별 이용률이다."""

    def __init__(self, n_features: int):
        super().__init__()
        self.frequency = nn.Parameter(torch.randn(n_features, 4) * 0.1)
        self.embedding_weight = nn.Parameter(torch.empty(n_features, 8, 4))
        nn.init.uniform_(self.embedding_weight, -1 / math.sqrt(8), 1 / math.sqrt(8))
        self.embedding_bias = nn.Parameter(torch.zeros(n_features, 4))
        widths = [n_features * 5, *HIDDEN, 1]
        self.layers = nn.ModuleList(HeadLinear(a, b) for a, b in zip(widths[:-1], widths[1:]))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, z, missing):
        angle = 2 * math.pi * z[..., None] * self.frequency
        trig = torch.cat((torch.cos(angle), torch.sin(angle)), dim=-1)
        embedded = F.relu(torch.einsum("njk,jkd->njd", trig, self.embedding_weight) + self.embedding_bias)
        x = torch.cat((embedded.flatten(1), missing), dim=1)
        for layer in self.layers[:-1]:
            x = self.dropout(F.relu(layer(x)))
        return F.softplus(self.layers[-1](x).squeeze(-1))


def time_index(timestamps) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """행을 시각별로 모으는 색인. 집합 오차를 재려면 같은 시각의 발전소가 한 배치에 있어야 한다."""
    codes, _ = pd.factorize(timestamps, sort=True)
    return codes, np.argsort(codes, kind="stable"), np.r_[0, np.cumsum(np.bincount(codes))]


def time_batches(index, seed: int, epoch: int):
    """시각 8개씩 묶은 배치: (행 번호, 배치 안 시각 번호, 시각 수)."""
    codes, order, offsets = index
    times = np.random.default_rng(seed * 10000 + epoch).permutation(len(offsets) - 1)
    for start in range(0, len(times), TIMES_PER_BATCH):
        selected = times[start:start + TIMES_PER_BATCH]
        rows = np.concatenate([order[offsets[t]:offsets[t + 1]] for t in selected])
        yield rows, np.searchsorted(np.sort(selected), codes[rows]), len(selected)


def losses(prediction, target, capacity, k, groups, local_time, n_times: int, scale: float):
    """머리별 (발전소 손실, 집합 손실). scale은 시각당 평균 가중 용량이다."""
    weighted = capacity[:, None] * (prediction - target[:, None]) * k[:, None]
    site = weighted.abs().sum(0) / (n_times * scale)
    assign = F.one_hot(local_time * 2 + groups, num_classes=n_times * 2).T.to(prediction.dtype)
    return site, (assign @ weighted).abs().sum(0) / (n_times * scale)


def schedule(epoch: int) -> tuple[float, float]:
    """epoch의 (학습률, 집합 손실 비중)."""
    if epoch < WARMUP:
        return LEARNING_RATE, 0.0
    if epoch < STAGE1:
        return LEARNING_RATE, 0.5
    return 3e-5 + 0.5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * (epoch - STAGE1) / (TOTAL - STAGE1 - 1))), 0.75


def train_epoch(model, optimizer, scaler, x, y, capacity, k, groups, index, scale, seed, epoch, group_share, device) -> float:
    """한 epoch을 학습하고 평균 손실을 돌려준다."""
    torch.manual_seed(seed * 10000 + epoch)
    model.train()
    total, n = 0.0, 0
    for rows, local, n_times in time_batches(index, seed, epoch):
        z, missing = scaler.transform(x[rows], device)
        args = [torch.as_tensor(a[rows], device=device) for a in (y, capacity, k, groups)]
        local = torch.as_tensor(local, dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        site, group = losses(model(z, missing), *args, local, n_times, scale)
        loss = ((1 - group_share) * site + group_share * group).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
        optimizer.step()
        total += float(loss.detach()) * n_times
        n += n_times
    return total / n


def fit(x: np.ndarray, energy, capacity, k, groups, timestamps, seed: int, device="cpu", epochs: int = TOTAL) -> tuple[SiteNetwork, Scaler]:
    """시드 하나를 학습한다. groups는 0(G1) 또는 1(G2)이다."""
    device = torch.device(device)
    x, capacity, k = np.asarray(x, np.float32), np.asarray(capacity, np.float32), np.asarray(k, np.float32)
    groups = np.asarray(groups, np.int64)
    y = np.clip(np.asarray(energy, np.float32) / capacity, 0, 1.2)
    if not np.isfinite(y).all():
        raise ValueError("학습 목표에 결측이나 무한대가 있다")
    index, scaler = time_index(timestamps), Scaler().fit(x)
    scale = float(np.sum(capacity.astype(np.float64) * k) / (len(index[2]) - 1))
    torch.manual_seed(seed)
    model = SiteNetwork(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    for epoch in range(epochs):
        rate, group_share = schedule(epoch)
        for g in optimizer.param_groups:
            g["lr"] = rate
        train_epoch(model, optimizer, scaler, x, y, capacity, k, groups, index, scale, seed, epoch, group_share, device)
    return model, scaler


def predict(models: list[tuple[SiteNetwork, Scaler]], x: np.ndarray, capacity, batch: int = 2048) -> np.ndarray:
    """시드 평균 발전량(kWh) 예측. 머리 4개의 평균을 시드마다 구해 다시 평균한다."""
    out = np.zeros(len(x), np.float64)
    for model, scaler in models:
        model.eval()
        device = next(model.parameters()).device
        with torch.no_grad():
            for start in range(0, len(x), batch):
                p = model(*scaler.transform(x[start:start + batch], device)).mean(1)
                out[start:start + batch] += p.cpu().numpy().astype(np.float64) / len(models)
    return out * np.asarray(capacity, float)
