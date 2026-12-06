"""Continuous vector density contours in pre-period standard deviation units."""
from plate_canvas import PageCanvas, TABLES, PANELS
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from matplotlib.colors import LinearSegmentedColormap
import matplotlib as mpl
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde
import plate_structure as structure
import plate_transfer as transfer
def _blend_rgb(hex_outer: str, hex_core: str, t: float) -> tuple[float, float, float]:
    c0 = np.array(mpl.colors.to_rgb(hex_outer))
    c1 = np.array(mpl.colors.to_rgb(hex_core))
    return tuple((1.0 - t) * c0 + t * c1)

def draw_smooth_nested_cloud(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    density: np.ndarray,
    hex_outer: str,
    hex_core: str,
    *,
    n_layers: int = 20,
    thresh: float = 0.055,
    max_alpha: float = 0.44,
    log_gain: float | None = None,
    zorder: float = 1.0,
) -> None:
    """Draw a silky, seam-free, 100% pure-vector gradient cloud using nested
    filled contour polygons (0 raster bitmaps, 0 band seam hairlines).
    """
    zmax = float(np.nanmax(density))
    if zmax <= 0:
        return
    zn = np.clip(density / zmax, 0.0, 1.0)
    if log_gain is not None:
        zn = np.log1p(log_gain * zn) / np.log1p(log_gain)

    levels = thresh + (0.94 - thresh) * (np.linspace(0.0, 1.0, n_layers) ** 1.18)
    step_alpha = 1.0 - (1.0 - max_alpha) ** (1.0 / n_layers)

    for i, lvl in enumerate(levels):
        t = i / max(1, n_layers - 1)
        rgb = _blend_rgb(hex_outer, hex_core, t)
        cf = ax.contourf(
            x,
            y,
            zn,
            levels=[float(lvl), 1.05],
            colors=[rgb],
            alpha=step_alpha,
            antialiased=True,
            zorder=zorder,
        )
        cf.set_rasterized(False)

def draw_gradient_swatch(
    canvas: PageCanvas,
    x: float,
    y: float,
    label: str,
    hex_outer: str,
    hex_core: str,
    *,
    bar_w: float = 22.0,
    bar_h: float = 5.4,
    max_alpha: float = 0.72,
) -> None:
    """Pure-vector glass-smooth mini gradient swatch bar (opaque pre-composited
    against white so adjacent strips never double-blend)."""
    n_seg = 48
    seg_w = bar_w / n_seg
    top_y = y - bar_h / 2.0
    white = np.array([1.0, 1.0, 1.0])
    for i in range(n_seg):
        t = (i + 0.5) / n_seg
        rgb = np.array(_blend_rgb(hex_outer, hex_core, t))
        alpha = 0.08 + (max_alpha - 0.08) * (t ** 0.90)
        comp = tuple((1.0 - alpha) * white + alpha * rgb)
        canvas.fig.patches.append(
            Rectangle(
                ((x + i * seg_w) / canvas.w, 1.0 - (top_y + bar_h) / canvas.h),
                (seg_w + (0.08 if i < n_seg - 1 else 0.0)) / canvas.w,
                bar_h / canvas.h,
                transform=canvas.fig.transFigure,
                facecolor=comp,
                edgecolor="none",
                zorder=3,
            )
        )
    canvas.fig.patches.append(
        Rectangle(
            (x / canvas.w, 1.0 - (top_y + bar_h) / canvas.h),
            bar_w / canvas.w,
            bar_h / canvas.h,
            transform=canvas.fig.transFigure,
            facecolor="none",
            edgecolor="#CBD5E1",
            linewidth=0.45,
            zorder=4,
        )
    )
    canvas.txt(x + bar_w + 5.0, y, label, va="center", color="#2B3440")

def editing_plate(data) -> PageCanvas:

    canvas = PageCanvas(236, "A")
    papers, external, summary, means, estimates, notes = data

    canvas.panel_title(10, 15, "a", "Human–AI hybridization continuum")
    canvas.txt(
        440,
        15,
        "69,100 texts",
        size=9.5,
        weight="bold",
        ha="right",
        bbox={"boxstyle": "round,pad=0.33", "fc": structure.SHADE, "ec": "none"},
    )

    ax = canvas.add_ax(48, 60, 236, 222)
    structure.continuum_axes(
        ax,
        (-3.35, 9.4),
        (-2.85, 6.2),
        [-2, 0, 2, 4, 6, 8],
        [-2, 0, 2, 4, 6],
        reference_bottom=-2.15,
    )

    x, y = np.meshgrid(np.linspace(*ax.get_xlim(), 180), np.linspace(*ax.get_ylim(), 150))
    positions = np.vstack([x.ravel(), y.ravel()])

    edited = {key for key, _ in structure.CHAIN[1:]}
    edited.update(key for key, _, _, _ in structure.INTERNAL[-2:])
    human_pts = papers.loc[papers.regime.eq(structure.CHAIN[0][0]), structure.XY].dropna().to_numpy().T
    edited_pts = papers.loc[papers.regime.isin(edited), structure.XY].dropna().to_numpy().T

    z_h = gaussian_kde(human_pts)(positions).reshape(x.shape)
    z_e = gaussian_kde(edited_pts)(positions).reshape(x.shape)

    draw_smooth_nested_cloud(
        ax, x, y, z_h, "#6BAED6", "#134B8A",
        n_layers=20, thresh=0.06, max_alpha=0.40, log_gain=12.0, zorder=0.8,
    )
    draw_smooth_nested_cloud(
        ax, x, y, z_e, "#F0A084", "#C84B31",
        n_layers=20, thresh=0.06, max_alpha=0.34, log_gain=12.0, zorder=0.9,
    )
    draw_gradient_swatch(canvas, 48, 324, "Pre-2023 human density", "#6BAED6", "#134B8A")
    draw_gradient_swatch(canvas, 184, 324, "Edited / LLM density", "#F0A084", "#C84B31")

    structure.chain_callouts(canvas, ax, means)

    canvas.txt(302, 59, "External cohorts", size=9.3, weight="bold")
    canvas.txt(440, 59, "1D (SD)", ha="right", size=8.5)
    for i, row in enumerate(external.itertuples(index=False)):
        marker, color, hollow = structure.external_style(canvas, row)
        structure.cohort_marker(ax, row.plot_x_z_ScaleInv, row.plot_y_z_1D, marker, color, hollow)
        yy = 77 + 20 * i
        canvas.key_item(302, yy, row.label, color, marker, hollow=hollow)
        canvas.txt(440, yy, f"{row.plot_y_z_1D:+.2f}", ha="right")

    structure.draw_internal(canvas, ax, means)
    canvas.key_item(17, 343, "7B hybridization sequence", canvas.pal["primary"], "o", line="-")
    for (key, label, marker, color), (kx, ky) in zip(
        structure.INTERNAL, [(153, 343), (275, 343), (17, 359), (153, 359), (275, 359)]
    ):
        canvas.key_item(kx, ky, label, canvas.pal[color], marker)
    canvas.txt(
        10,
        380,
        "Internal and STEM scores use the pre-2023 reference. Reviews use matched human baselines.",
        color=canvas.pal["muted"],
    )

    structure.fig3_benchmark(canvas, estimates, notes)
    return canvas

def pretraining_plate(data) -> PageCanvas:

    df, cohorts, effects, counts, metrics = data
    c = PageCanvas(182, "A")

    c.panel_title(7, 15, "a", "Pretraining corpora in 1D structural space")
    c.txt(8, 33, f"Pretraining and readability-filtered corpora · N = {len(df):,} · pre-2023 ref.", color=transfer.NEUTRAL)
    ax = c.add_ax(48, 53, 209, 148)
    ax.set(
        xlim=(-3.35, 9.4),
        ylim=(-2.85, 6.2),
        xticks=[-2, 0, 2, 4, 6, 8],
        yticks=[-2, 0, 2, 4, 6],
    )
    ax.axvline(0.0, color=structure.RULE, lw=0.6, zorder=0)
    ax.axhline(0.0, color=structure.RULE, lw=0.6, zorder=0)
    ax.set_xlabel("Scale-invariant score (SD)", labelpad=4)
    ax.set_ylabel("1D structural log-odds (SD)", labelpad=4)

    x, y = np.meshgrid(np.linspace(-3.35, 9.4, 180), np.linspace(-2.85, 6.2, 150))
    positions = np.vstack([x.ravel(), y.ravel()])

    human_pts = cohorts[transfer.COHORTS[0][0]][["z_ScaleInv", "z_1D"]].dropna().to_numpy().T
    synth_pts = pd.concat([cohorts[spec[0]] for spec in transfer.COHORTS[-3:]])[
        ["z_ScaleInv", "z_1D"]
    ].dropna().to_numpy().T

    z_h = gaussian_kde(human_pts)(positions).reshape(x.shape)
    z_s = gaussian_kde(synth_pts)(positions).reshape(x.shape)

    draw_smooth_nested_cloud(
        ax, x, y, z_h, "#6BAED6", "#134B8A",
        n_layers=20, thresh=0.06, max_alpha=0.40, log_gain=12.0, zorder=0.8,
    )
    draw_smooth_nested_cloud(
        ax, x, y, z_s, "#F0A084", "#C84B31",
        n_layers=20, thresh=0.06, max_alpha=0.35, log_gain=12.0, zorder=0.9,
    )
    draw_gradient_swatch(c, 48, 242, "Human STEM/arXiv", "#6BAED6", "#134B8A", bar_w=18.0)
    draw_gradient_swatch(c, 162, 242, "Synthetic Cosmopedia", "#F0A084", "#C84B31", bar_w=18.0)

    c.txt(276, 54, "Cohort centroids", size=9, weight="bold")
    c.txt(445, 54, "Routed p / z1D", ha="right", weight="bold")
    for i, (name, label, role, marker) in enumerate(transfer.COHORTS):
        sample = cohorts[name]
        xx, yy = sample.z_ScaleInv, sample.z_1D
        color = c.pal[role]
        ax.plot(xx.mean(), yy.mean(), marker, ms=5.6, mfc=color, mec="white", mew=0.65, zorder=5)
        row_y = 73 + 13.2 * i
        c.key_item(279, row_y, label, color, marker)
        c.txt(445, row_y, f"{sample.v22_prob.mean():.2f} / {sample.z_1D.mean():+.1f}", ha="right")

    transfer.effect_panel(c, effects)
    transfer.relative_tiers(c, counts, metrics)
    return c
