"""Vẽ Hình 1.1: dòng thời gian của AI (hàng trên) và của AI trong y tế – tài chính (hàng dưới).

Chạy:  python -m tieuluan.ch1_overview.figures
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from tieuluan.common.plotting import INK, INK2, MUTED, SERIES, save

# (năm, nhãn) – mỗi mốc đều được trích dẫn trong Chương 1
AI_EVENTS = [
    (1943, "Nơ-ron\nMcCulloch–Pitts"), (1950, "Phép thử\nTuring"), (1956, "Hội thảo\nDartmouth"),
    (1958, "Perceptron"), (1986, "Lan truyền\nngược"), (1997, "LSTM;\nDeep Blue"), (2012, "AlexNet"),
    (2017, "Transformer"), (2022, "ChatGPT"), (2025, "Tác tử AI;\nmô hình suy luận"),
]
APPLIED_EVENTS = [
    (1952, "Markowitz:\ndanh mục"), (1968, "Altman:\nZ-score"), (1976, "MYCIN:\nhệ chuyên gia"),
    (1990, "Mạng nơ-ron\ndự báo phá sản"), (2016, "CNN phát hiện\nbệnh võng mạc\ntiểu đường"),
    (2018, "IDx-DR: AI chẩn đoán\nđộc lập được FDA\ncấp phép"), (2020, "Học máy\nđịnh giá tài sản"),
    (2023, "LLM y khoa\n(Med-PaLM)"),
]
WINTERS = [(1974, 1980), (1987, 1993)]


def timeline():
    """Các mốc xếp theo thứ tự thời gian, cách đều nhau (không theo tỉ lệ năm) để nhãn không chồng lên nhau."""
    events = sorted([(y, t, 0) for y, t in AI_EVENTS] + [(y, t, 1) for y, t in APPLIED_EVENTS])
    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.axhline(0, color=MUTED, lw=1.2, zorder=1)
    for start, end in WINTERS:                       # dải xám: hai "mùa đông AI"
        inside = [i for i, (y, _, _) in enumerate(events) if start <= y <= end]
        if inside:
            left, right = min(inside) - 0.45, max(inside) + 0.45
        else:                                        # không có mốc nào trong khoảng: vẽ dải hẹp giữa hai mốc
            before = max(i for i, (y, _, _) in enumerate(events) if y < start)
            left, right = before + 0.2, before + 0.8
        ax.axvspan(left, right, color="#ececec", zorder=0)
        ax.text((left + right) / 2, 2.55, f"mùa đông AI\n{start}–{end}", ha="center", va="top", fontsize=8, color=INK2)
    seen = {0: 0, 1: 0}
    for x, (year, label, track) in enumerate(events):
        side, color = (1, SERIES[0]) if track == 0 else (-1, SERIES[1])
        level = 0.75 + 0.85 * (seen[track] % 2)
        seen[track] += 1
        ax.plot([x, x], [0, side * (level - 0.25)], color=color, lw=1, zorder=2)
        ax.scatter([x], [0], s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(x, side * level, f"{year}\n{label}", ha="center", va="bottom" if side > 0 else "top",
                fontsize=8, color=INK, linespacing=1.1)
    ax.text(-0.6, 2.9, "Sự phát triển của AI", color=SERIES[0], fontsize=10, fontweight="bold", ha="left")
    ax.text(-0.6, -3.05, "AI trong y tế và tài chính", color=SERIES[1], fontsize=10, fontweight="bold", ha="left")
    ax.set_xlim(-0.8, len(events) - 0.2)
    ax.set_ylim(-3.2, 3.1)
    ax.axis("off")
    return save(fig, "ch1_overview", "ch1_timeline")


if __name__ == "__main__":
    print(timeline())
