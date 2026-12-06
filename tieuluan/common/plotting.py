"""Kiểu vẽ chung cho mọi hình của tiểu luận: màu, phông, lưới nhạt, lưu PNG 200 dpi.

Bảng màu lấy từ bộ màu đã kiểm định cho người mù màu (xanh, cam, xanh ngọc, vàng... theo thứ tự cố định).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.paths import FIGURES  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, MUTED, GRID = "#191919", "#666666", "#9c9c9c", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, chapter: str, name: str):
    """Lưu hình vào figures/tieuluan/<chương>/<tên>.png và trả về đường dẫn."""
    folder = FIGURES / "tieuluan" / chapter
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
