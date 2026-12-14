"""Matplotlib settings shared by the figure scripts (plain matplotlib)."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt


def apply_style(sizes=(8, 7, 7)) -> None:
    """Publication settings: font sizes (labels, legend, ticks), open frame, outward ticks,
    frameless legends, left-aligned regular titles, 400-dpi tight saving, embedded TrueType fonts."""
    base, secondary, tick = sizes
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": secondary, "xtick.labelsize": tick, "ytick.labelsize": tick,
        "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
        "figure.dpi": 200, "savefig.dpi": 400, "savefig.bbox": "tight",
        "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.labelweight": "normal",
        "lines.linewidth": 1.5, "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel_letter(ax, letter: str, dx: float = -0.18, dy: float = 1.02, case: str = "upper") -> None:
    """Bold panel letter outside the top-left corner of ``ax`` (one point above the base size)."""
    s = letter.upper() if case == "upper" else letter.lower()
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold",
            fontsize=plt.rcParams["font.size"] + 1, va="bottom", ha="left")


def set_frame(ax, style: str = "open") -> None:
    """Show the left and bottom spines ('open'), all four ('boxed') or none ('none')."""
    show = {"open": (False, False, True, True), "boxed": (True, True, True, True),
            "none": (False, False, False, False)}[style]
    for side, vis in zip(("top", "right", "bottom", "left"), show):
        ax.spines[side].set_visible(vis)
    if style == "none":
        ax.tick_params(length=0)
