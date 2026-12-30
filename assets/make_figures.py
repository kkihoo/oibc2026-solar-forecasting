"""README 그림 3장을 만든다. 결과 수치는 results/에서 읽고, 개념도는 난수로 만든 합성 예시다."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, TEAL, GRAY = "#257de0", "#f47230", "#00b894", "#c9c9c9"
TEXT, SUB, LINE, BOX = "#191919", "#666666", "#e5e5e5", "#f5f6f8"
PX = 72 / 100  # 100 dpi에서 1px에 해당하는 pt
plt.rcParams.update({"font.family": "Malgun Gothic", "svg.fonttype": "path", "svg.hashsalt": "solar", "axes.unicode_minus": False,
                     "text.color": TEXT, "font.size": 18 * PX})


def canvas(width: int, height: int):
    """픽셀 좌표를 그대로 쓰는 흰 도화지. 원점은 왼쪽 위다."""
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor="#ffffff")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def text(ax, x, y, s, size=18, color=TEXT, bold=False, ha="left", va="center"):
    ax.text(x, y, s, fontsize=size * PX, color=color, weight="bold" if bold else "normal", ha=ha, va=va)


def bar(ax, x, top, width, bottom, color):
    ax.add_patch(Rectangle((x, min(top, bottom)), width, abs(bottom - top), color=color, lw=0))


def save(fig, name: str) -> None:
    fig.savefig(HERE / name, metadata={"Date": None})
    plt.close(fig)


def concept() -> None:
    """발전소별 오차가 집합 안에서 지워지는 모습."""
    error = np.round(np.random.default_rng(3).normal(10, 34, 12))  # 모두가 조금씩 많게 예측하는 공통 성분을 둔다
    groups = (np.arange(0, 12, 2), np.arange(1, 12, 2))
    left = [sum(error[g]) for g in groups]
    zero, scale = 300, 1.2
    fig, ax = canvas(1200, 570)
    text(ax, 50, 52, "발전소를 하나씩 보면", 26, bold=True)
    text(ax, 50, 88, "오차가 그대로 쌓인다", 20, SUB)
    text(ax, 560, 52, "두 집합으로 묶으면", 26, bold=True)
    text(ax, 560, 88, "넘친 오차와 모자란 오차가 서로 지워진다", 20, SUB)
    text(ax, 1150, 52, "설명용 합성 예시", 18, SUB, ha="right")
    ax.plot([520, 520], [40, 530], color=LINE, lw=1)

    ax.plot([50, 480], [zero, zero], color=SUB, lw=1)
    for i, e in enumerate(error):
        bar(ax, 56 + 36 * i, zero - scale * e, 22, zero, BLUE if e > 0 else ORANGE)
    text(ax, 50, 462, "오차 크기의 합", 20, SUB)
    text(ax, 50, 505, f"{np.abs(error).sum():,.0f} kWh", 34, bold=True)

    for k, g in enumerate(groups):
        x0, total = 560 + 310 * k, 0.0
        ax.plot([x0, x0 + 280], [zero, zero], color=SUB, lw=1)
        for i, e in enumerate(error[g]):
            bar(ax, x0 + 6 + 36 * i, zero - scale * total, 22, zero - scale * (total + e), BLUE if e > 0 else ORANGE)
            total += e
            ax.plot([x0 + 28 + 36 * i, x0 + 42 + 36 * i + (14 if i == 5 else 0)], [zero - scale * total] * 2, color=GRAY, lw=1)
        bar(ax, x0 + 236, zero - scale * total, 30, zero, TEAL)
        text(ax, x0 + 251, zero - scale * total + (-18 if total > 0 else 18), f"{abs(total):,.0f}", 20, TEAL, True, "center")
        text(ax, x0, 138, f"집합 {k + 1}", 20, bold=True)
    text(ax, 560, 462, "집합마다 남는 오차의 합", 20, SUB)
    text(ax, 560, 505, f"{np.abs(left).sum():,.0f} kWh", 34, TEAL, True)

    x = 780
    for color, label in ((BLUE, "예측이 많음"), (ORANGE, "예측이 적음"), (TEAL, "남는 오차")):
        bar(ax, x, 498, 14, 512, color)
        text(ax, x + 20, 505, label, 18, SUB)
        x += 130
    save(fig, "concept.svg")


def pipeline() -> None:
    """처리 흐름: 위는 예측, 아래는 집합 구성."""
    boxes = [[("하루 전 기상 예보", "전날 17시까지 공개된 값만", False), ("AIFS 입력 대체", "일사 예보를 절반씩 섞음", True),
              ("발전소별 예측 8종", "트리 모델 6종, 신경망 2종", False)],
             [("용량과 기상 지점", "발전소 253개소", False), ("두 집합 배정", "정수계획으로 지점별 균형", True),
              ("집합 합산과 보정", "시간별 최종 예측", True)]]
    fig, ax = canvas(1200, 400)
    w, h, xs, ys = 320, 120, (50, 440, 830), (45, 235)
    for y, row in zip(ys, boxes):
        for x, (title, note, core) in zip(xs, row):
            ax.add_patch(Rectangle((x, y), w, h, color=BLUE if core else BOX, lw=0))
            text(ax, x + w / 2, y + 45, title, 24, "#ffffff" if core else TEXT, True, "center")
            text(ax, x + w / 2, y + 82, note, 19, "#ffffff" if core else SUB, ha="center")

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=SUB, lw=1.4, shrinkA=0, shrinkB=0))
    for y in ys:
        for x in xs[:2]:
            arrow((x + w + 8, y + h / 2), (x + w + 62, y + h / 2))
    arrow((xs[2] + w / 2, ys[0] + h + 8), (xs[2] + w / 2, ys[1] - 8))
    save(fig, "pipeline.svg")


def score_steps() -> None:
    """공식 점수 S의 단계별 증가분."""
    d = pd.read_csv(HERE.parent / "results" / "contribution_steps.csv")
    gain = d.gain_krw / 1e4
    fig, ax = canvas(1200, 520)
    text(ax, 50, 50, "공식 점수 S의 단계별 증가분", 26, bold=True)
    text(ax, 50, 86, "첫 제출에서 최종 제출까지의 순차 누적 증가분이며 요소별 효과를 따로 잰 값이 아니다", 19, SUB)
    x0, scale, y, start = 430, 590 / gain.sum(), 135, 0.0
    ax.plot([x0, x0], [122, 480], color=LINE, lw=1)
    for name, g in zip(d.step, gain):
        text(ax, x0 - 20, y + 14, name, 20, ha="right")
        bar(ax, x0 + scale * start, y, max(scale * g, 2), y + 28, BLUE)
        text(ax, x0 + scale * (start + g) + 12, y + 14, f"+{g:,.0f}만 원", 20, bold=True)
        start += g
        ax.plot([x0 + scale * start] * 2, [y + 28, y + 58], color=GRAY, lw=1)
        y += 58
    text(ax, x0 - 20, y + 14, "합계", 20, bold=True, ha="right")
    bar(ax, x0, y, scale * start, y + 28, GRAY)
    text(ax, x0 + scale * start + 12, y + 14, f"+{start:,.0f}만 원", 20, bold=True)
    save(fig, "score_steps.svg")


if __name__ == "__main__":
    concept()
    pipeline()
    score_steps()
