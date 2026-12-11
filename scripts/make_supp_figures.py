"""Compile Consolidated Supplementary Figures (Figure_S1 .. Figure_S6) in the Locked
Mandarin Orange (#FD550A) × Forest Green (#005C47) × Crest Yellow (#E0F354) Triad.

Suite Architecture (redundant count-only charts already tabulated in Tables S1/S4/S7 pruned;
all unselected substantive panels from previous main figures cleanly collaged into SI):
  - Figure_S1: Global Geographical Distribution Heatmap of Audited Scholarly & Dissertation Corpora
               (Robinson world choropleth across 143 countries/territories + Top-14 countries + 4-tier regional strata)
  - Figure_S2: Century Stylistic Dimensionality D_eff(t) [collaged from old Fig. 6a-left], 26-Lustrum (ψ₁, ψ₂)
               Trajectory, and Multi-Metric Historical ITS Level Jumps (β₂) & Velocity Breaks (β₃)
  - Figure_S3: Greater China Elite Institution–Advantageous Discipline Census (N = 34,903) [collaged from old Fig. 3a–c]
               and Ten-Discipline Within-Journal FE Cadence Compression [collaged from old Fig. 2b]
  - Figure_S4: Multi-Regime 2016–2026 Archived Degree-Thesis (ETD) Natural Experiment (N = 3,067, 176 Chapters)
               & Pre-LLM Journal/Thesis Regulatory Double-Bind False-Positive Audit [unifying old Fig. 3d & Fig. S5]
  - Figure_S5: Five-Fold Out-of-Journal Validation of HoloCadence-1D (N = 23,987), Disjoint-Cluster 4-Task Ablation,
               and Nyquist Lab-Verification Horizon [collaging old Fig. 5a–d & Fig. S4b]
  - Figure_S6: Multi-Discipline Fact-Anchored Qwen4-35B-A3B 12-Topology Paragraph-Splicing & Multi-Peak Haar
               Localization Benchmark (N = 2,520 Full Texts Across 75 Journals)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Polygon
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from figure_style import (  # noqa: E402
    C_BG,
    C_CREST,
    C_GRID,
    C_INDIGO,
    C_MUTED,
    C_OCHRE,
    C_RIBBON,
    C_SLATE,
    C_STEEL,
    C_STEEL_EDGE,
    C_STEEL_FILL,
    HEIGHT_2X2_IN,
    OUT_ROOT,
    RES_10,
    RES_40,
    RES_70,
    RIBBON_ALPHA,
    WIDTH_IN,
    configure_rc,
    place_lattice_tags_2x2,
    save_fig_pair,
    style_ax,
)

import pyogrio as _pyogrio
NE_SHP = Path(_pyogrio.__file__).resolve().parent / "tests" / "fixtures" / "naturalearth_lowres" / "naturalearth_lowres.shp"


def compute_empirical_nyquist_curve() -> tuple[list[int], list[float]]:
    """Load audited 18-lab Nyquist sentence-horizon scaling curve."""
    nyq = json.loads((RES_70 / "nyquist_18lab_scaling_summary.json").read_text(encoding="utf-8"))
    return [int(x) for x in nyq["budgets"]], [float(x) for x in nyq["auroc_pct"]]


def build_figure_s1() -> tuple[Path, Path]:
    """Figure S1: Global Geographical Distribution Heatmap of Audited Scholarly & Dissertation Samples."""
    configure_rc()
    dist_path = RES_40 / "global_country_sample_distribution.json"
    dist = json.loads(dist_path.read_text(encoding="utf-8"))
    iso_counts: dict[str, int] = dict(dist["combined_by_iso3"])
    # Ensure minor territories extracted earlier are folded cleanly
    iso_counts["CHN"] = int(iso_counts.get("CHN", 0)) + int(dist["unmapped_minor_territories"].get("Hong Kong SAR", 0))
    iso_counts["CIV"] = int(iso_counts.get("CIV", 0)) + int(dist["unmapped_minor_territories"].get("Côte d’Ivoire", 0))
    iso_counts["BIH"] = int(iso_counts.get("BIH", 0)) + int(dist["unmapped_minor_territories"].get("Bosnia & Herzegovina", 0))
    iso_counts["DOM"] = int(iso_counts.get("DOM", 0)) + int(dist["unmapped_minor_territories"].get("Dominican Republic", 0))

    gdf = gpd.read_file(NE_SHP)
    gdf = gdf[gdf["name"] != "Antarctica"].copy()
    clean_isos = []
    for _, row in gdf.iterrows():
        nm = str(row["name"])
        iso = str(row["iso_a3"])
        if iso == "-99":
            if "France" in nm:
                iso = "FRA"
            elif "Norway" in nm:
                iso = "NOR"
            elif "Somaliland" in nm:
                iso = "SOM"
            elif "Kosovo" in nm:
                iso = "XKX"
        clean_isos.append(iso)
    gdf["iso_clean"] = clean_isos
    gdf["sample_n"] = [int(iso_counts.get(c, 0)) for c in gdf["iso_clean"]]
    gdf["log_n"] = np.log10(gdf["sample_n"].astype(float) + 1.0)
    gdf_rob = gdf.to_crs("+proj=robin")

    # Strictly lightness-monotonic OKLCH-aligned sequential ramp from warm cream-lime -> Crest Yellow #E0F354 -> Emerald -> Forest Green #005C47
    cmap_triad = LinearSegmentedColormap.from_list(
        "triad_crest_forest",
        ["#FAF4DC", "#E0F354", "#86C44A", "#238F62", "#005C47", "#062F25"],
        N=256,
    )
    vmax_log = float(np.log10(36500.0))

    fig = plt.figure(figsize=(WIDTH_IN, 158.0 / 25.4))
    ax_map = fig.add_axes([0.025, 0.495, 0.950, 0.462])
    ax_b = fig.add_axes([0.145, 0.068, 0.345, 0.288])
    ax_c = fig.add_axes([0.635, 0.068, 0.340, 0.288])

    # --- Panel a: Robinson World Choropleth Heatmap ---
    ax_map.set_axis_off()
    tf = Transformer.from_crs("EPSG:4326", "+proj=robin", always_xy=True)

    # Ocean envelope & subtle graticules (-60..84 lat, -180..180 lon)
    lats_b = np.linspace(-60.0, 84.0, 180)
    lons_b = np.linspace(-180.0, 180.0, 180)
    ring_ll = (
        [(-180.0, la) for la in lats_b]
        + [(lo, 84.0) for lo in lons_b]
        + [(180.0, la) for la in lats_b[::-1]]
        + [(lo, -60.0) for lo in lons_b[::-1]]
    )
    rx, ry = tf.transform([p[0] for p in ring_ll], [p[1] for p in ring_ll])
    ocean_poly = gpd.GeoSeries([Polygon(zip(rx, ry))], crs="+proj=robin")
    ocean_poly.plot(ax=ax_map, color=C_BG, edgecolor=C_SLATE, linewidth=0.75, zorder=1)

    for lat_g in (-30.0, 0.0, 30.0, 60.0):
        gx, gy = tf.transform(lons_b, np.full_like(lons_b, lat_g))
        gpd.GeoSeries([LineString(zip(gx, gy))], crs="+proj=robin").plot(ax=ax_map, color=C_GRID, linewidth=0.38, linestyle="--", zorder=2)
    for lon_g in (-120.0, -60.0, 0.0, 60.0, 120.0):
        gx, gy = tf.transform(np.full_like(lats_b, lon_g), lats_b)
        gpd.GeoSeries([LineString(zip(gx, gy))], crs="+proj=robin").plot(ax=ax_map, color=C_GRID, linewidth=0.38, linestyle="--", zorder=2)

    # Zero-sample vs Positive-sample polygons
    gdf_zero = gdf_rob[gdf_rob["sample_n"] == 0]
    gdf_pos = gdf_rob[gdf_rob["sample_n"] > 0]
    if len(gdf_zero) > 0:
        gdf_zero.plot(ax=ax_map, color="#EFE7D6", edgecolor="#B2A898", linewidth=0.25, zorder=3)
    gdf_pos.plot(
        ax=ax_map,
        column="log_n",
        cmap=cmap_triad,
        vmin=0.0,
        vmax=vmax_log,
        edgecolor="#2C4A42",
        linewidth=0.28,
        zorder=4,
    )

    # Highlight 3 primary natural-experiment hubs with crisp Mandarin Orange #FD550A rings & labels
    hubs = [
        (114.0, 31.5, -18.0e5, -23.0e5, "Greater China\n36,460"),
        (-96.0, 38.5, -36.0e5, -18.0e5, "USA & Canada\n5,994"),
        (8.0, 50.5, -42.0e5, 19.5e5, "UK & W. Europe\n8,125"),
    ]
    for lon_h, lat_h, dx, dy, lbl in hubs:
        hx, hy = tf.transform(lon_h, lat_h)
        ax_map.plot([hx], [hy], marker="o", markersize=5.2, markerfacecolor="none", markeredgecolor=C_OCHRE, markeredgewidth=1.35, zorder=7)
        ax_map.plot([hx, hx + dx * 0.68], [hy, hy + dy * 0.68], color=C_OCHRE, linewidth=0.75, zorder=6)
        ax_map.text(
            hx + dx,
            hy + dy,
            lbl,
            fontsize=7.0,
            fontweight="bold",
            color=C_SLATE,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFDF8", "edgecolor": C_OCHRE, "linewidth": 0.75},
            zorder=8,
        )

    ax_map.set_title("Global geographical distribution of geocoded scholarly & dissertation samples (143 countries/territories)", fontsize=8.1, fontweight="bold", pad=3.5, color=C_SLATE)

    # 100% pure-vector horizontal colorbar directly beneath the Robinson globe (zero raster bitmaps in SI!)
    from matplotlib.patches import Rectangle
    cax = fig.add_axes([0.27, 0.472, 0.46, 0.016])
    cax.set_xlim(0.0, vmax_log)
    cax.set_ylim(0.0, 1.0)
    n_seg = 96
    edges_v = np.linspace(0.0, vmax_log, n_seg + 1)
    for idx_s in range(n_seg):
        x0_s, x1_s = float(edges_v[idx_s]), float(edges_v[idx_s + 1])
        col_s = cmap_triad((idx_s + 0.5) / n_seg)
        # overlap adjacent vector strips by 0.002 to prevent sub-pixel PDF anti-aliasing hairlines
        cax.add_patch(Rectangle((x0_s, 0.0), (x1_s - x0_s) + 0.003, 1.0, facecolor=col_s, edgecolor="none"))
    cax.set_yticks([])
    tick_ns = [0, 10, 100, 1000, 10000, 35000]
    cax.set_xticks([float(np.log10(v + 1.0)) for v in tick_ns])
    cax.set_xticklabels(["0", "10", "10²", "10³", "10⁴", "3.5×10⁴"])
    cax.tick_params(axis="x", labelsize=7.0, width=0.55, length=2.2, pad=1.5)
    for sp in cax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.60)
        sp.set_color(C_SLATE)
    cax.set_xlabel("Geocoded articles & dissertations per country/region (log₁₀ scale)", fontsize=7.1, labelpad=1.8, color=C_SLATE)

    # --- Panel b: Top-12 Country/Territory Breakdown (log₁₀ scale) ---
    style_ax(ax_b, show_grid=True)
    top_items = [
        ("Mainland+HK/MO", int(iso_counts["CHN"]), C_OCHRE, C_OCHRE),
        ("United States", int(iso_counts["USA"]), C_INDIGO, C_INDIGO),
        ("United Kingdom", int(iso_counts["GBR"]), C_INDIGO, C_INDIGO),
        ("China Taiwan", int(iso_counts["TWN"]), C_OCHRE, C_OCHRE),
        ("Germany", int(iso_counts["DEU"]), C_STEEL_FILL, C_STEEL_EDGE),
        ("France", int(iso_counts["FRA"]), C_STEEL_FILL, C_STEEL_EDGE),
        ("Canada", int(iso_counts["CAN"]), C_INDIGO, C_INDIGO),
        ("Japan", int(iso_counts["JPN"]), C_STEEL_FILL, C_STEEL_EDGE),
        ("Switzerland", int(iso_counts["CHE"]), C_STEEL_FILL, C_STEEL_EDGE),
        ("Australia", int(iso_counts["AUS"]), C_INDIGO, C_INDIGO),
        ("Netherlands", int(iso_counts["NLD"]), C_STEEL_FILL, C_STEEL_EDGE),
        ("Italy", int(iso_counts["ITA"]), C_STEEL_FILL, C_STEEL_EDGE),
    ]
    yb = np.arange(len(top_items))
    b_logs = [np.log10(float(x[1])) for x in top_items]
    ax_b.barh(
        yb,
        b_logs,
        height=0.62,
        color=[x[2] for x in top_items],
        alpha=0.90,
        edgecolor=[x[3] for x in top_items],
        linewidth=0.70,
    )
    for yi, lgv, (_, raw_n, _, _) in zip(yb, b_logs, top_items):
        ax_b.text(lgv + 0.08, yi, f"{raw_n:,}", va="center", ha="left", fontsize=7.0, color=C_SLATE)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[0] for x in top_items])
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 5.55)
    ax_b.set_xticks([0, 1, 2, 3, 4, 5])
    ax_b.set_title("Top-12 country/region cohorts", pad=4.0, fontweight="bold")
    ax_b.set_xlabel("Sample count log₁₀(n)")

    # --- Panel c: Regional Stratification Across the 4 Nested Empirical Tiers ---
    style_ax(ax_c, show_grid=True)
    tiers_lbl = ["1M Century\nE7 DiD", "1M Century\nE4 DiD", "GC Elite\nCensus", "Degree\nTheses"]
    # Express each tier as stacked regional shares (%) with exact total N annotated above
    # Tier 1: E7 Matched DiD (GC 153,655 vs Anglo 124,394 = 278,049)
    # Tier 2: E4 Matched DiD (Non-Anglo 94,446 vs Anglo 86,171 = 180,617)
    # Tier 3: Greater China Census (Mainland 31,626 + HK/Macau 2,821 + Taiwan 2,456 -> Mainland 29,626 / HK-TW 5,277 = 34,903)
    # Tier 4: Degree Theses (Mainland 52 + HK/TW 1,618 vs Anglo/Intl 1,397 = 3,067)
    gc_sh = np.asarray([153655 / 278049 * 100.0, 0.0, 100.0, (52 + 1618) / 3067 * 100.0])
    ang_sh = np.asarray([124394 / 278049 * 100.0, 86171 / 180617 * 100.0, 0.0, 1397 / 3067 * 100.0])
    oth_sh = np.asarray([0.0, 94446 / 180617 * 100.0, 0.0, 0.0])

    xc = np.arange(len(tiers_lbl))
    bw = 0.52
    h_gc = ax_c.bar(xc, gc_sh, width=bw, color=C_OCHRE, alpha=0.90, edgecolor=C_OCHRE, linewidth=0.70, label="Greater China")
    h_an = ax_c.bar(xc, ang_sh, bottom=gc_sh, width=bw, color=C_INDIGO, alpha=0.90, edgecolor=C_INDIGO, linewidth=0.70, label="Anglophone")
    h_ot = ax_c.bar(xc, oth_sh, bottom=gc_sh + ang_sh, width=bw, color=C_STEEL_FILL, alpha=0.92, edgecolor=C_STEEL_EDGE, linewidth=0.70, label="Non-Anglo global")
    totals_txt = ["278.0k", "180.6k", "34.9k", "3.07k"]
    for xi, t_str in enumerate(totals_txt):
        ax_c.text(xi, 103.0, t_str, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_SLATE)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(tiers_lbl)
    ax_c.set_ylim(0, 132)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_title("Regional design across 4 tiers", pad=4.0, fontweight="bold")
    ax_c.set_ylabel("Cohort composition (%)")
    ax_c.legend(handles=[h_gc, h_an, h_ot], loc="upper right", ncol=2, frameon=False, handlelength=0.85, columnspacing=0.45, borderaxespad=0.12)

    for tag, xf, yf in [("a", 0.014, 0.980), ("b", 0.014, 0.392), ("c", 0.518, 0.392)]:
        fig.text(xf, yf, tag, fontsize=9.5, fontweight="bold", family="Times New Roman", va="top", ha="left", color=C_SLATE)
    return save_fig_pair(fig, "Figure_S1")


def build_figure_s2() -> tuple[Path, Path]:
    """Figure S2: Century Stylistic Dimensionality D_eff(t) [collaged from old Fig. 6a-left],
    26-Lustrum 2D (ψ₁, ψ₂) Trajectory, and Multi-Metric Historical ITS Matrices (β₂ & β₃)."""
    configure_rc()
    c1m = json.loads((RES_40 / "century_1m_manifold_and_events_summary.json").read_text(encoding="utf-8"))
    mg = c1m["manifold_geometry_1900_2026"]
    lus_map = mg["five_year_lustrum_series_1900_2025"]
    vel_ratio = float(mg["llm_vs_century_median_velocity_ratio"])

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.145, right=0.980, top=0.922, bottom=0.115, wspace=0.44, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: 1900–2026 Effective Stylistic Dimensionality D_eff(t) [collaged from old Fig. 6a-left!]
    yrs, deffs, p1_r, p2_h = [], [], [], []
    for k in sorted(lus_map, key=lambda s: int(s)):
        yi = int(k)
        if 1900 <= yi <= 2025:
            yrs.append(yi + 2 if yi < 2025 else 2025)
            deffs.append(float(lus_map[k]["effective_stylistic_dim_Deff"]))
            p1_r.append(float(lus_map[k]["psi_1_raw_mean"]))
            p2_h.append(float(lus_map[k]["psi_2_hypotactic_mean"]))
    ya = np.asarray(yrs)
    da = np.asarray(deffs)
    pre_m = ya <= 2022
    post_join = (~pre_m) | (ya == ya[pre_m][-1])
    ax_a.plot(ya[pre_m], da[pre_m], color=C_INDIGO, linewidth=1.35, marker="D", markersize=2.6, label="1900–2022 human")
    ax_a.plot(ya[post_join], da[post_join], color=C_OCHRE, linewidth=1.60, marker="D", markersize=3.5, label="2023–2026 Gen-LLM")
    ax_a.axvline(2023, color=C_OCHRE, linestyle="--", linewidth=0.85)
    ax_a.text(1903, da[0] - 0.32, f"1900: {da[0]:.2f}", fontsize=7.0, color=C_INDIGO)
    ax_a.text(2019, da[-2] + 0.20, f"2020: {da[-2]:.2f}", fontsize=7.0, ha="right", color=C_INDIGO)
    ax_a.text(2021, 2.35, f"2023–26: {da[-1]:.2f}\n({vel_ratio:.2f}× vel.)", fontsize=7.0, ha="right", color=C_OCHRE, fontweight="bold")
    ax_a.set_xlim(1897, 2029)
    ax_a.set_ylim(1.90, 6.75)
    ax_a.set_yticks([2.0, 3.0, 4.0, 5.0, 6.0])
    ax_a.set_title("Stylistic dimensionality D_eff(t)", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Publication year (26 lustrums)")
    ax_a.set_ylabel("Effective dim. D_eff")
    ax_a.legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.2)

    # Panel b: 26-Lustrum 2D (ψ₁, ψ₂) Manifold Trajectory
    p1 = np.asarray(p1_r)
    p2 = np.asarray(p2_h)
    ax_b.plot(p1[pre_m], p2[pre_m], color=C_INDIGO, linewidth=1.15, alpha=0.85)
    early = ya <= 1947
    mid = (ya > 1947) & (ya <= 1987)
    mod = (ya > 1987) & (ya <= 2022)
    ax_b.plot(p1[early], p2[early], linestyle="none", marker="o", markersize=3.2, color=C_MUTED, label="1900–45")
    ax_b.plot(p1[mid], p2[mid], linestyle="none", marker="s", markersize=3.2, color=C_INDIGO, label="1950–85")
    ax_b.plot(p1[mod], p2[mod], linestyle="none", marker="D", markersize=3.3, markerfacecolor=C_STEEL_FILL, markeredgecolor=C_STEEL_EDGE, label="1990–22")
    ax_b.plot(p1[post_join], p2[post_join], color=C_OCHRE, linewidth=1.55, marker="D", markersize=4.1, label="2023–26")
    ax_b.text(p1[0] - 0.15, p2[0] + 0.16, "1900", fontsize=7.0, ha="center", color=C_SLATE)
    ax_b.text(p1[9] + 0.08, p2[9] - 0.13, "1945", fontsize=7.0, ha="left", color=C_SLATE)
    ax_b.text(p1[-2] + 0.10, p2[-2] + 0.16, "2020", fontsize=7.0, ha="left", color=C_INDIGO)
    ax_b.text(p1[-1] + 0.04, p2[-1] - 0.18, "2025", fontsize=7.0, ha="center", color=C_OCHRE, fontweight="bold")
    ax_b.set_xlim(-2.05, 0.72)
    ax_b.set_ylim(-1.62, 0.65)
    ax_b.set_title("26-lustrum (ψ₁, ψ₂) manifold", pad=5.0, fontweight="bold")
    ax_b.set_xlabel("Cadence coordinate ψ₁")
    ax_b.set_ylabel("Hypotactic coordinate ψ₂")
    ax_b.legend(loc="upper left", ncol=2, frameon=False, handlelength=0.8, columnspacing=0.45, borderaxespad=0.18)

    # Panel c & Panel d: Multi-Metric Historical ITS Level Jumps (β₂ z) & Slope Breaks (β₃ z)
    ev_map = c1m["quasi_causal_7_historical_events"]
    ev_order = [
        ("E1_1946_PostWWII_Anglophone_BigScience", "E1 1946"),
        ("E2_1979_ICMJE_Vancouver_IMRaD_Standardization", "E2 1979"),
        ("E3_1992_LaTeX_ArXiv_And_PC_WordProcessing", "E3 1992"),
        ("E4_2007_OnlineMegaJournal_And_GlobalSCI_Expansion", "E4 2007"),
        ("E5_2017_Wave1_NeuralMT_And_CloudGrammarPolishing", "E5 2017"),
        ("E6_2020_COVID19_EmergencyFastTrack_Placebo", "E6 2020"),
        ("E7_2023_Wave2_Generative_LLM_Discontinuity", "E7 2023"),
    ]
    metrics = [
        ("iqr_scale_inv", "IQR", "o", C_INDIGO, C_INDIGO, -0.22),
        ("med20_32_share", "20–32w", "s", C_STEEL_FILL, C_STEEL_EDGE, -0.07),
        ("eap_per_1k", "EAP/1k", "^", C_MUTED, C_MUTED, 0.07),
        ("neural_structural_prob", "1D prob", "D", C_OCHRE, C_OCHRE, 0.22),
    ]
    ye = np.arange(len(ev_order))
    e_labs = [x[1] for x in ev_order]
    ax_c.axvline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    ax_d.axvline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    for mk, mlab, mrk, mfc, mec, dy in metrics:
        z2 = [float(ev_map[ek]["within_journal_genre_modality_its"][mk]["level_jump_z"]) for ek, _ in ev_order]
        z3 = [float(ev_map[ek]["within_journal_genre_modality_its"][mk]["slope_kink_z"]) for ek, _ in ev_order]
        ax_c.plot(z2, ye + dy, linestyle="none", marker=mrk, markersize=3.3, markerfacecolor=mfc, markeredgecolor=mec, label=mlab)
        ax_d.plot(z3, ye + dy, linestyle="none", marker=mrk, markersize=3.3, markerfacecolor=mfc, markeredgecolor=mec, label=mlab)

    for ax_i, ttl, xl, xlim_v in [
        (ax_c, "Multi-metric ITS level jumps (β₂)", "Level-jump z-score (σ)", (-12, 28)),
        (ax_d, "Multi-metric ITS slope breaks (β₃)", "Velocity-break z-score (σ)", (-27, 49)),
    ]:
        ax_i.set_yticks(ye)
        ax_i.set_yticklabels(e_labs)
        ax_i.invert_yaxis()
        ax_i.set_xlim(*xlim_v)
        ax_i.set_ylim(len(ev_order) - 0.35, -1.75)
        ax_i.set_title(ttl, pad=5.0, fontweight="bold")
        ax_i.set_xlabel(xl)
        ax_i.legend(loc="upper right", ncol=2, frameon=False, handlelength=0.8, columnspacing=0.5, borderaxespad=0.15)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.515, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_S2")


def build_figure_s3() -> tuple[Path, Path]:
    """Figure S3: Greater China Census (N = 34,903) [collaged from old Fig. 3a–c]
    + Ten-Field Within-Journal FE Cadence Compression [collaged from old Fig. 2b]."""
    configure_rc()
    c7c = json.loads((RES_40 / "paper7c_100k_v23_census_summary.json").read_text(encoding="utf-8"))
    c1m = json.loads((RES_40 / "century_1m_manifold_and_events_summary.json").read_text(encoding="utf-8"))
    deb = json.loads((RES_40 / "data_cleaning_and_debias_100k_audit.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.165, right=0.980, top=0.922, bottom=0.115, wspace=0.46, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: Greater China 6 Elite Institutional Blocks (B1–B6) Jump
    blk_map = c7c["gc_oa_fulltext_by_6_blocks"]
    era_all = c7c["gc_oa_fulltext_by_era"]
    blk_order = [
        ("ALL", "All GC OA"),
        ("B1_Mainland_DoubleFirstClass", "B1 DFC Univ."),
        ("B2_Mainland_Added6_Special", "B2 Added-6"),
        ("B3_CAS_1stLevelPhD", "B3 CAS Inst."),
        ("B4_CAMS_Biomedical", "B4 CAMS Med"),
        ("B5_HK_Macau_Elite", "B5 HK/Macau"),
        ("B6_Taiwan_Elite_AcademiaSinica", "B6 Taiwan/AS"),
    ]
    a_labs, pre_5pct, post_1pct, post_5pct = [], [], [], []
    for bk, blab in blk_order:
        a_labs.append(blab)
        if bk == "ALL":
            n0 = era_all["E0_Wave0_2016_2019"]["n"]
            n1 = era_all["E1_Wave1_2020_2022"]["n"]
            pre_w = (n0 * era_all["E0_Wave0_2016_2019"]["v23_oof_flagged_5pct"] + n1 * era_all["E1_Wave1_2020_2022"]["v23_oof_flagged_5pct"]) / (n0 + n1)
            pre_5pct.append(float(pre_w))
            post_1pct.append(float(era_all["E2_Wave2_2023_2026"]["v23_oof_flagged_1pct"]))
            post_5pct.append(float(era_all["E2_Wave2_2023_2026"]["v23_oof_flagged_5pct"]))
        else:
            pre_5pct.append(float(blk_map[bk]["Pre2023_OnlineEra"]["v23_oof_flagged_5pct"]))
            post_1pct.append(float(blk_map[bk]["Post2023_LLMEra"]["v23_oof_flagged_1pct"]))
            post_5pct.append(float(blk_map[bk]["Post2023_LLMEra"]["v23_oof_flagged_5pct"]))
    ya = np.arange(len(a_labs))
    for yi, v0, v2 in zip(ya, pre_5pct, post_5pct):
        ax_a.plot([v0, v2], [yi, yi], color=C_MUTED, linewidth=1.00, zorder=2)
    h_pre, = ax_a.plot(pre_5pct, ya, linestyle="none", marker="o", markersize=3.5, color=C_INDIGO, label="16–22 (5%)", zorder=3)
    h_p1, = ax_a.plot(post_1pct, ya, linestyle="none", marker="^", markersize=3.7, markerfacecolor=C_STEEL_FILL, markeredgecolor=C_STEEL_EDGE, markeredgewidth=0.95, label="23+ (1%)", zorder=4)
    h_post, = ax_a.plot(post_5pct, ya, linestyle="none", marker="D", markersize=3.5, color=C_OCHRE, label="23+ (5%)", zorder=5)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(a_labs)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 96)
    ax_a.set_ylim(len(a_labs) - 0.35, -1.95)
    ax_a.set_title("Greater China 6-block jump (34.9k)", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Conformal 1D structural flag (%)")
    ax_a.legend(handles=[h_pre, h_p1, h_post], loc="upper left", ncol=3, frameon=False, handlelength=0.9, columnspacing=0.5, borderaxespad=0.15)

    # Panel b: 2023–2026 Lexical-Evasion vs Deep-Cadence Scissors (E7 & GC−Anglo DiD)
    e7 = c1m["quasi_causal_7_historical_events"]["E7_2023_Wave2_Generative_LLM_Discontinuity"]
    its7 = e7["within_journal_genre_modality_its"]
    did7 = e7["quasi_causal_did"]
    b_cats = ["2023 Jump\n(ITS β₂)", "23–26 Slope\n(ITS β₃)", "GC−Anglo\n(DiD 1D)", "GC−Anglo\n(DiD ψ₁)"]
    lex_z = [
        float(its7["eap_per_1k"]["level_jump_z"]),
        float(its7["eap_per_1k"]["slope_kink_z"]),
        float(did7["eap_per_1k"]["did_z"]),
        -float(did7["iqr_scale_inv"]["did_z"]),
    ]
    cad_z = [
        float(its7["psi_1"]["level_jump_z"]),
        float(its7["neural_structural_prob"]["slope_kink_z"]),
        float(did7["neural_structural_prob"]["did_z"]),
        float(did7["psi_1"]["did_z"]),
    ]
    xb = np.arange(len(b_cats))
    bw = 0.34
    ax_b.axhline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    b1 = ax_b.bar(xb - bw / 2, lex_z, width=bw, color=C_INDIGO, alpha=0.88, edgecolor=C_INDIGO, linewidth=0.75, label="EAP / IQR")
    b2 = ax_b.bar(xb + bw / 2, cad_z, width=bw, color=C_OCHRE, alpha=0.92, edgecolor=C_OCHRE, linewidth=0.75, label="1D cadence / ψ₁")
    ax_b.text(xb[0] - bw / 2, lex_z[0] + 2.0, "+23.3σ", ha="center", va="bottom", fontsize=7.0, color=C_INDIGO)
    ax_b.text(xb[1] - bw / 2, lex_z[1] - 2.2, "−22.7σ", ha="center", va="top", fontsize=7.0, color=C_INDIGO)
    ax_b.text(xb[1] + bw / 2, cad_z[1] + 2.0, "+44.1σ", ha="center", va="bottom", fontsize=7.0, color=C_OCHRE)
    ax_b.text(xb[2] + bw / 2, cad_z[2] + 2.0, "+15.8σ", ha="center", va="bottom", fontsize=7.0, color=C_OCHRE)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(b_cats)
    ax_b.set_ylim(-35, 65)
    ax_b.set_yticks([-20, 0, 20, 40])
    ax_b.set_title("Lexical evasion vs 1D cadence scissors", pad=5.0, fontweight="bold")
    ax_b.set_ylabel("Quasi-causal z-statistic (σ)")
    ax_b.legend(handles=[b1, b2], loc="upper right", frameon=False, handlelength=1.1, borderaxespad=0.2)

    # Panel c: 10-Discipline Explicit Lexical Suppression vs Conformal 1D Shift
    gd_map = c7c["gc_oa_fulltext_by_10_verified_disciplines"]
    c_order = [
        ("BioMed_Clinical", "BioMed-Clin"),
        ("MathStat", "Math/Stat"),
        ("ChemMater", "Chem/Mater"),
        ("BioMed_Basic", "BioMed-Bas"),
        ("CompAI", "Comp/AI"),
        ("HumSocPsych", "Hum/Soc"),
        ("EcoEnv", "Eco/Env"),
        ("PhysEng", "Phys/Eng"),
        ("EconMgmt", "Econ/Mgmt"),
        ("EarthHydro", "Earth/Hydro"),
    ]
    c_labs, c_lex, c_1d = [], [], []
    for dk, dlab in c_order:
        w2 = gd_map[dk]["E2_Wave2_2023_2026"]
        c_labs.append(dlab)
        c_lex.append(float(w2["llm_any_marker_pct"]))
        c_1d.append(float(w2["v23_oof_flagged_5pct"]))
    yc = np.arange(len(c_labs))
    for yi, vl, v1 in zip(yc, c_lex, c_1d):
        ax_c.plot([vl, v1], [yi, yi], color=C_MUTED, linewidth=1.00, zorder=2)
    hl, = ax_c.plot(c_lex, yc, linestyle="none", marker="o", markersize=3.5, color=C_INDIGO, label="Lexical marker", zorder=3)
    h1, = ax_c.plot(c_1d, yc, linestyle="none", marker="D", markersize=3.4, color=C_OCHRE, label="1D structural", zorder=4)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(c_labs)
    ax_c.invert_yaxis()
    ax_c.set_xlim(44, 96)
    ax_c.set_ylim(len(c_labs) - 0.35, -2.15)
    ax_c.set_title("Lexical suppression vs 1D shift (2023+)", pad=5.0, fontweight="bold")
    ax_c.set_xlabel("Post-2023 prevalence (%)")
    ax_c.legend(handles=[hl, h1], loc="upper left", ncol=2, frameon=False, handlelength=1.0, columnspacing=0.6, borderaxespad=0.2)

    # Panel d: Ten-Field Within-Journal FE Cadence Compression [collaged from old Fig. 2b!]
    disc_map = deb["econometric_debiasing_b1_to_b4"]["by_10_verified_disciplines_fe_and_reweighted"]
    disc_order = [
        ("PhysEng", "Phys/Eng"),
        ("EarthHydro", "Earth/Hydro"),
        ("HumSocPsych", "Hum/Soc"),
        ("ChemMater", "Chem/Mater"),
        ("EcoEnv", "Eco/Env"),
        ("EconMgmt", "Econ/Mgmt"),
        ("BioMed_Basic", "BioMed-Bas"),
        ("CompAI", "Comp/AI"),
        ("BioMed_Clinical", "BioMed-Clin"),
        ("MathStat", "Math/Stat"),
    ]
    d_labs, d_doc_fe, d_f16_fe = [], [], []
    for dk, dlab in disc_order:
        d_labs.append(dlab)
        d_doc_fe.append(float(disc_map[dk]["whole_doc_iqr"]["within_journal_x_genre_fe_delta"]))
        d_f16_fe.append(float(disc_map[dk]["length_invariant_fixed16_iqr"]["within_journal_x_genre_fe_delta"]))
    yd = np.arange(len(d_labs))
    ax_d.axvline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    for yi, v_doc, v_16 in zip(yd, d_doc_fe, d_f16_fe):
        ax_d.plot([v_doc, v_16], [yi, yi], color=C_MUTED, linewidth=1.00, zorder=2)
    h_doc, = ax_d.plot(d_doc_fe, yd, linestyle="none", marker="o", markersize=3.5, color=C_INDIGO, label="Doc IQR FE", zorder=3)
    h_f16, = ax_d.plot(d_f16_fe, yd, linestyle="none", marker="D", markersize=3.4, color=C_OCHRE, label="16-sent FE", zorder=4)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(d_labs)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-1.58, 0.22)
    ax_d.set_ylim(len(d_labs) - 0.35, -2.15)
    ax_d.set_title("Within-journal FE across 10 fields", pad=5.0, fontweight="bold")
    ax_d.set_xlabel("Within-J×G FE ΔIQR (words)")
    ax_d.legend(handles=[h_doc, h_f16], loc="upper left", ncol=2, frameon=False, handlelength=1.0, columnspacing=0.6, borderaxespad=0.2)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.518, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_S3")


def build_figure_s4() -> tuple[Path, Path]:
    """Figure S4: Archived Degree-Thesis Natural Experiment (2016–2026, N = 3,067 & 176 Chapters)
    & Pre-LLM Journal/Thesis Regulatory Double-Bind False-Positive Audit."""
    configure_rc()
    etd = json.loads((RES_40 / "degree_thesis_natural_experiment_summary.json").read_text(encoding="utf-8"))
    pilot = json.loads((RES_10 / "pilot_empirical_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.175, right=0.980, top=0.922, bottom=0.115, wspace=0.46, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: Pre-LLM Human Thesis & Journal Commercial AIGC False-Positive Injustice vs HoloCadence-1D
    e1 = etd["finding_ETD1_pre_llm_commercial_false_positive_injustice"]
    hl = e1["headline_all_pre_llm_2016_2022_human_theses"]
    ft_pre = e1["fulltext_whole_theses_pre_llm"]
    p_era = pilot["by_era_and_retraction"]
    n_e0_p = p_era["E0_EarlyOnline_2016_2019"]["n"]
    n_e1_p = p_era["E1_MatureOnline_2020_2022"]["n"]
    naive_pre_gc = (
        n_e0_p * p_era["E0_EarlyOnline_2016_2019"]["naive_aigc_screen_flag_share_pct"]
        + n_e1_p * p_era["E1_MatureOnline_2020_2022"]["naive_aigc_screen_flag_share_pct"]
    ) / (n_e0_p + n_e1_p)

    a_items = [
        ("ETD 20% gate", float(hl["comm_aigc_redline_20pct_pct"]), C_INDIGO, C_INDIGO),
        ("ETD 30% gate", float(hl["comm_aigc_redline_30pct_pct"]), C_INDIGO, C_INDIGO),
        ("FT ETD 20%", float(ft_pre["comm_aigc_redline_20pct_pct"]), C_STEEL_FILL, C_STEEL_EDGE),
        ("Pre-23 Journal", float(naive_pre_gc), C_STEEL_FILL, C_STEEL_EDGE),
        ("1D ETD (5%)", float(hl["v30_flag_5pct_pct"]), C_OCHRE, C_OCHRE),
        ("1D ETD (1%)", float(hl["v30_flag_1pct_pct"]), C_OCHRE, C_OCHRE),
        ("1D Body ch.", 0.0, C_OCHRE, C_OCHRE),
    ]
    ya = np.arange(len(a_items))
    ax_a.axvline(5.0, color=C_OCHRE, linestyle="--", linewidth=0.80, alpha=0.75)
    ax_a.barh(
        ya,
        [x[1] for x in a_items],
        height=0.56,
        color=[x[2] for x in a_items],
        alpha=0.90,
        edgecolor=[x[3] for x in a_items],
        linewidth=0.72,
    )
    for yi, (_, av, _, _) in enumerate(a_items):
        ax_a.text(max(av, 5.2) + 1.4, yi, f"{av:.1f}%", va="center", ha="left", fontsize=7.0, color=C_SLATE)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([x[0] for x in a_items])
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 79)
    ax_a.set_title("Pre-2023 thesis & journal FPR", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Pre-LLM human false-positive rate (%)")

    # Panel b: Annual 2016–2026 Degree-Thesis Trajectory (N = 3,067)
    ann = etd["finding_ETD2_post2023_cross_regime_divergence_and_sci_contrast"]["annual_trajectory_2016_2026"]
    yrs = np.asarray([int(y) for y in sorted(ann, key=int)], dtype=float)
    c20 = np.asarray([float(ann[str(int(y))]["comm_aigc_redline_20pct_pct"]) for y in yrs])
    c30 = np.asarray([float(ann[str(int(y))]["comm_aigc_redline_30pct_pct"]) for y in yrs])
    v30_y = np.asarray([float(ann[str(int(y))]["v30_flag_5pct_pct"]) for y in yrs])

    ax_b.axvline(2023.0, color=C_OCHRE, linestyle="--", linewidth=0.85)
    hc2, = ax_b.plot(yrs, c20, color=C_INDIGO, linewidth=1.25, linestyle="--", marker="o", markersize=2.8, label="Comm. 20% gate")
    hc3, = ax_b.plot(yrs, c30, color=C_SLATE, linewidth=1.10, linestyle=":", marker="^", markersize=3.0, markerfacecolor=C_STEEL_FILL, markeredgecolor=C_STEEL_EDGE, label="Comm. 30% gate")
    h3, = ax_b.plot(yrs, v30_y, color=C_OCHRE, linewidth=1.55, marker="D", markersize=3.3, label="HoloCadence-1D")
    ax_b.set_xlim(2015.4, 2026.6)
    ax_b.set_xticks([2016, 2019, 2022, 2024, 2026])
    ax_b.set_ylim(-2, 108)
    ax_b.set_yticks([0, 25, 50, 75])
    ax_b.set_title("Annual ETD trajectory (2016–2026)", pad=5.0, fontweight="bold")
    ax_b.set_xlabel("Thesis defense year")
    ax_b.set_ylabel("Flagged thesis share (%)")
    ax_b.legend(handles=[hc2, hc3, h3], loc="upper left", frameon=False, handlelength=1.1, borderaxespad=0.18)

    # Panel c: Cross-Regime Regulatory Double-Bind (Mainland vs HK/TW vs Anglophone)
    reg = etd["finding_ETD2_post2023_cross_regime_divergence_and_sci_contrast"]["by_regime_and_era"]
    r_keys = [
        ("Mainland_China_ETD", "Mainland\nETD"),
        ("HK_TW_GreaterChina_ETD", "HK / TW\nETD"),
        ("Anglophone_Peer_ETD", "Anglo.\nPeer ETD"),
    ]
    c_labs, lex_d, v30_d = [], [], []
    for rk, rlab in r_keys:
        pre_r = reg[rk]["Pre_LLM_2016_2022"]
        post_r = reg[rk]["Post_LLM_2023_2026"]
        c_labs.append(rlab)
        lex_d.append(float(post_r["llm_any_marker_pct"]) - float(pre_r["llm_any_marker_pct"]))
        v30_d.append(float(post_r["v30_flag_5pct_pct"]) - float(pre_r["v30_flag_5pct_pct"]))
    xc = np.arange(len(c_labs))
    bw = 0.33
    blx = ax_c.bar(xc - bw / 2, lex_d, width=bw, color=C_INDIGO, alpha=0.88, edgecolor=C_INDIGO, linewidth=0.75, label="Lexical marker Δ")
    bv3 = ax_c.bar(xc + bw / 2, v30_d, width=bw, color=C_OCHRE, alpha=0.92, edgecolor=C_OCHRE, linewidth=0.75, label="HoloCadence 1D Δ")
    for xi, lv, vv in zip(xc, lex_d, v30_d):
        ax_c.text(xi - bw / 2, lv + 1.1, f"+{lv:.1f}", ha="center", va="bottom", fontsize=7.0, color=C_INDIGO)
        ax_c.text(xi + bw / 2, vv + 1.1, f"+{vv:.1f}", ha="center", va="bottom", fontsize=7.0, color=C_OCHRE)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_labs)
    ax_c.set_ylim(0, 56)
    ax_c.set_yticks([0, 15, 30, 45])
    ax_c.set_title("Cross-regime lexical vs 1D shift", pad=5.0, fontweight="bold")
    ax_c.set_ylabel("Post−Pre prevalence Δ (pp)")
    ax_c.legend(handles=[blx, bv3], loc="upper left", frameon=False, handlelength=1.05, borderaxespad=0.2)

    # Panel d: Multi-Chapter Full-Text Dissertation Profile (38 PDFs, 176 Chapters)
    ch_map = etd["finding_ETD3_fulltext_multichapter_thesis_profile"]["chapter_by_chapter_profile"]
    ch_order = [
        ("Abstract", "Abs"),
        ("Introduction", "Intro"),
        ("Literature_Review", "LitRev"),
        ("Methodology", "Meth"),
        ("Results_Experiments", "Res"),
        ("Conclusion", "Conc"),
    ]
    d_labs = [x[1] for x in ch_order]
    ch_comm_pre = [float(ch_map[k]["Pre_LLM_2016_2022"]["comm_aigc_redline_20pct_pct"]) for k, _ in ch_order]
    ch_v30_pre = [float(ch_map[k]["Pre_LLM_2016_2022"]["v30_flag_5pct_pct"]) for k, _ in ch_order]
    ch_v30_post = [float(ch_map[k]["Post_LLM_2023_2026"]["v30_flag_5pct_pct"]) for k, _ in ch_order]
    xd = np.arange(len(d_labs))
    h_cp, = ax_d.plot(xd, ch_comm_pre, color=C_INDIGO, linestyle="--", linewidth=1.20, marker="s", markersize=3.0, label="Pre Comm. 20%")
    h_vp, = ax_d.plot(xd, ch_v30_pre, color=C_STEEL, linestyle="-", linewidth=1.25, marker="o", markersize=3.2, markerfacecolor=C_STEEL_FILL, markeredgecolor=C_STEEL_EDGE, label="Pre 1D (5%)")
    h_vo, = ax_d.plot(xd, ch_v30_post, color=C_OCHRE, linestyle="-", linewidth=1.50, marker="D", markersize=3.4, label="Post 1D (5%)")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(d_labs)
    ax_d.set_ylim(-5, 98)
    ax_d.set_yticks([0, 25, 50, 75])
    ax_d.set_title("Multi-chapter ETD profile (176 ch.)", pad=5.0, fontweight="bold")
    ax_d.set_xlabel("Canonical dissertation chapter")
    ax_d.set_ylabel("Flagged chapter share (%)")
    ax_d.legend(handles=[h_cp, h_vp, h_vo], loc="upper right", frameon=False, handlelength=1.1, borderaxespad=0.18)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.518, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_S4")


def build_figure_s5() -> tuple[Path, Path]:
    """Figure S5: Five-Fold Out-of-Journal Validation of HoloCadence-1D (N = 23,987),
    4-Task Outer-Cluster Ablation (24 Clusters), and Nyquist Lab-Verification Horizon."""
    configure_rc()
    arena = json.loads((RES_40 / "holocadence_v30_same_arena_summary.json").read_text(encoding="utf-8"))
    ab = json.loads((RES_70 / "holocadence_4task_ablation_summary.json").read_text(encoding="utf-8"))
    etd = json.loads((RES_40 / "degree_thesis_natural_experiment_summary.json").read_text(encoding="utf-8"))
    v23_val = json.loads((RES_40 / "proshield_v23_100k_validation_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.155, right=0.980, top=0.922, bottom=0.115, wspace=0.44, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: Pre-LLM Out-of-Journal FPR (5% & 1% Split-Conformal Tiers)
    sp_a = arena["arena_A_pre_llm_oof_specificity"]
    g_sp = sp_a["by_5_harmonized_genres"]
    pdf_sp = sp_a["arxiv_2col_compiled_pdfs_pre_2021"]
    etd_hl = etd["finding_ETD1_pre_llm_commercial_false_positive_injustice"]["headline_all_pre_llm_2016_2022_human_theses"]
    a_items = [
        ("arXiv PDF", float(pdf_sp["v30_holocadence_oof_fpr_5pct"]), float(pdf_sp["v30_holocadence_oof_fpr_1pct"])),
        ("Degree ETD", float(etd_hl["v30_flag_5pct_pct"]), float(etd_hl["v30_flag_1pct_pct"])),
        ("Review", float(g_sp["Review_Survey"]["v30_holocadence_oof_fpr_5pct"]), float(g_sp["Review_Survey"]["v30_holocadence_oof_fpr_1pct"])),
        ("Empirical", float(g_sp["Empirical_Research"]["v30_holocadence_oof_fpr_5pct"]), float(g_sp["Empirical_Research"]["v30_holocadence_oof_fpr_1pct"])),
        ("Clin. Trial", float(g_sp["ClinicalTrial_MetaAnalysis"]["v30_holocadence_oof_fpr_5pct"]), float(g_sp["ClinicalTrial_MetaAnalysis"]["v30_holocadence_oof_fpr_1pct"])),
        ("Brief/Let.", float(g_sp["BriefLetter_Communication"]["v30_holocadence_oof_fpr_5pct"]), float(g_sp["BriefLetter_Communication"]["v30_holocadence_oof_fpr_1pct"])),
        ("Perspective", float(g_sp["Perspective_Thematic"]["v30_holocadence_oof_fpr_5pct"]), float(g_sp["Perspective_Thematic"]["v30_holocadence_oof_fpr_1pct"])),
    ]
    ya = np.arange(len(a_items))
    bh = 0.35
    h_ref = ax_a.axvline(5.0, color=C_STEEL, linestyle="--", linewidth=0.95, alpha=0.85, label="5% nominal")
    h5 = ax_a.barh(ya - bh / 2, [x[1] for x in a_items], height=bh, color=C_OCHRE, alpha=0.90, edgecolor=C_OCHRE, linewidth=0.75, label="5% tier")
    h1 = ax_a.barh(ya + bh / 2, [x[2] for x in a_items], height=bh, color=C_INDIGO, alpha=0.88, edgecolor=C_INDIGO, linewidth=0.75, label="1% tier")
    ax_a.text(a_items[0][1] + 0.35, ya[0] - bh / 2, f"{a_items[0][1]:.2f}%", va="center", ha="left", fontsize=7.0, color=C_OCHRE)
    ax_a.text(a_items[1][1] + 0.35, ya[1] - bh / 2, f"{a_items[1][1]:.2f}%", va="center", ha="left", fontsize=7.0, color=C_OCHRE)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([x[0] for x in a_items])
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 12.8)
    ax_a.set_xticks([0, 3, 6, 9, 12])
    ax_a.set_title("Pre-LLM OOF false-positive rate", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Out-of-journal FPR (%)")
    ax_a.legend(handles=[h5, h1, h_ref], loc="upper right", frameon=False, handlelength=1.05, borderaxespad=0.2)

    # Panel b: Unified Zero-Buzzword Stealth (N=5,360), Full-Text Hybrid Splicing (N=800) & Stripped Wild AI (N=191)
    hyb = arena["arena_C_zero_buzzword_fulltext_human_llm_hybrids"]
    h_all = hyb["all_fulltext_hybrids_vs_pre_llm_fulltexts"]
    h_25 = hyb["hard_25pct_single_section_polish_vs_pre_llm_fulltexts"]
    st = arena["arena_B_zero_buzzword_stealth_5family_llm"]
    wd = arena["arena_D_wild_stripped_ai_disclosure_groundtruth"]["affirmative_ai_disclosed_vs_pre_llm_fulltexts"]
    wd_rates = arena["arena_D_wild_stripped_ai_disclosure_groundtruth"]["mean_flagged_5pct_rates"]
    wild_any_lex = float(v23_val["wild_stripped_ai_disclosure_validation"]["affirmative_ai_disclosed_post2023"]["llm_any_marker_pct"])

    b_cats = ["Stealth\nAUC", "Stealth\nTPR", "Hyb\nAUC", "25%\nTPR", "Wild\nAUC", "Wild\nFlag"]
    b_lex = [50.0, 5.0, 50.0, 5.0, 50.0, wild_any_lex]
    b_hc = [
        100.0 * float(st["v30_holocadence_auroc"]),
        float(st["v30_holocadence_tpr_at_5pct_prellm_fpr"]),
        100.0 * float(h_all["v30_holocadence_auroc"]),
        float(h_25["v30_holocadence_tpr_at_5pct_prellm_fpr"]),
        100.0 * float(wd["v30_holocadence_auroc"]),
        float(wd_rates["v30_holocadence_flagged_pct"]),
    ]
    xb = np.arange(len(b_cats))
    bw = 0.34
    hb_lx = ax_b.bar(xb - bw / 2, b_lex, width=bw, color=C_INDIGO, alpha=0.86, edgecolor=C_INDIGO, linewidth=0.75, label="Lexical rule")
    hb_hc = ax_b.bar(xb + bw / 2, b_hc, width=bw, color=C_OCHRE, alpha=0.92, edgecolor=C_OCHRE, linewidth=0.75, label="HoloCadence-1D")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(b_cats)
    ax_b.set_ylim(0, 120)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_title("Stealth, hybrid & stripped wild OOF", pad=5.0, fontweight="bold")
    ax_b.set_ylabel("AUROC or TPR@5% FPR (%)")
    ax_b.legend(handles=[hb_lx, hb_hc], loc="upper right", frameon=False, handlelength=1.0, borderaxespad=0.2)

    # Panel c: 4-Task × 4-Model Rung Outer-Cluster Ablation (N = 1,647, 24 Disjoint Clusters)
    t_keys = ["T1_Hybrid_HumanLLM", "T4_Stealth_AIGC", "T2_DiachronicManifold", "T3_AuthorFingerprint"]
    t_labs = ["T1\nHybrid", "T4\nStealth", "T2\nManifold", "T3\nAuth-W8"]
    m1_v = [100.0 * float(ab["four_task_breakdown"][k]["auroc_by_model_rung"]["M1_Lexical_EAP"]) for k in t_keys]
    m2_v = [100.0 * float(ab["four_task_breakdown"][k]["auroc_by_model_rung"]["M2_ProseShield_12Scalar"]) for k in t_keys]
    m3_v = [100.0 * float(ab["four_task_breakdown"][k]["auroc_by_model_rung"]["M3_Flat_Symbolic_Bag"]) for k in t_keys]
    m4_v = [100.0 * float(ab["four_task_breakdown"][k]["auroc_by_model_rung"]["M4_HoloCadence_1D"]) for k in t_keys]
    xc = np.arange(len(t_labs))
    bw_c = 0.20
    b_m1 = ax_c.bar(xc - 1.5 * bw_c, m1_v, width=bw_c, color=C_MUTED, alpha=0.85, edgecolor=C_MUTED, linewidth=0.65, label="M1")
    b_m2 = ax_c.bar(xc - 0.5 * bw_c, m2_v, width=bw_c, color=C_INDIGO, alpha=0.88, edgecolor=C_INDIGO, linewidth=0.65, label="M2")
    b_m3 = ax_c.bar(xc + 0.5 * bw_c, m3_v, width=bw_c, color=C_STEEL_FILL, alpha=0.92, edgecolor=C_STEEL_EDGE, linewidth=0.70, label="M3")
    b_m4 = ax_c.bar(xc + 1.5 * bw_c, m4_v, width=bw_c, color=C_OCHRE, alpha=0.92, edgecolor=C_OCHRE, linewidth=0.65, label="M4")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(t_labs)
    ax_c.set_ylim(40, 118)
    ax_c.set_yticks([40, 60, 80, 100])
    ax_c.set_title("4-task × 4-rung AUROC ablation", pad=5.0, fontweight="bold")
    ax_c.set_ylabel("Out-of-cluster AUROC (%)")
    ax_c.legend(handles=[b_m1, b_m2, b_m3, b_m4], loc="upper right", ncol=4, frameon=False, handlelength=0.8, columnspacing=0.45, borderaxespad=0.15)

    # Panel d: Nyquist Sentence-Horizon Law for Lexicon-Blind Group Syntactic Fingerprinting [from old Fig. 5d]
    ws, w_aucs = compute_empirical_nyquist_curve()
    t3_m2 = 100.0 * float(ab["four_task_breakdown"]["T3_AuthorFingerprint"]["auroc_by_model_rung"]["M2_ProseShield_12Scalar"])
    ax_d.axhline(50.0, color=C_STEEL, linestyle=":", linewidth=0.95, alpha=0.85, label="Random (50.0%)")
    ax_d.axhline(t3_m2, color=C_INDIGO, linestyle="--", linewidth=1.00, label=f"W=8 ceil ({t3_m2:.1f}%)")
    ax_d.plot(ws, w_aucs, color=C_OCHRE, linewidth=1.50, marker="D", markersize=3.8, markerfacecolor=C_CREST, markeredgecolor=C_OCHRE, markeredgewidth=1.0, label="18-lab |Σ|=48")
    ax_d.text(9.8, w_aucs[0] + 0.6, f"{w_aucs[0]:.1f}%", fontsize=7.0, ha="left", va="center", color=C_SLATE)
    ax_d.text(17.5, w_aucs[2] - 2.2, f"{w_aucs[2]:.1f}%", fontsize=7.0, ha="left", va="center", color=C_SLATE)
    ax_d.text(24.0, w_aucs[3] + 3.8, f"{w_aucs[3]:.1f}%", fontsize=7.0, ha="center", va="center", color=C_SLATE)
    ax_d.text(50.0, w_aucs[5] + 3.8, f"{w_aucs[5]:.1f}%", fontsize=7.0, ha="right", va="center", color=C_SLATE)
    ax_d.set_xlim(4, 54)
    ax_d.set_xticks([8, 16, 24, 36, 50])
    ax_d.set_ylim(45, 118)
    ax_d.set_yticks([50, 65, 80, 95])
    ax_d.set_title("Nyquist horizon for lab fingerprint", pad=5.0, fontweight="bold")
    ax_d.set_xlabel("Sentence horizon W (sentences)")
    ax_d.set_ylabel("Lab verification AUROC (%)")
    ax_d.legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.2)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.515, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_S5")


def build_figure_s6() -> tuple[Path, Path]:
    """Figure S6: Multi-Discipline Qwen4-35B-A3B 12-Topology Paragraph-Splicing & Multi-Peak Localization Benchmark (N=2,520)."""
    configure_rc()
    qwen4_path = RES_40 / "qwen4_2520_segment_localization_summary.json"
    q4 = json.loads(qwen4_path.read_text(encoding="utf-8"))
    reg_map = {r["regime"]: r for r in q4["regimes_12"]}
    st_map = {(s["stratum_axis"], s["stratum_value"]): s for s in q4["stratified_invariance"]}

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.175, right=0.980, top=0.922, bottom=0.115, wspace=0.50, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    contig_keys = [
        "R12_SinglePara_12pct",
        "R25_TwoPara_Contig_25pct",
        "R37_ThreePara_Contig_37pct",
        "R50_FourPara_Prefix_50pct",
        "R50_FourPara_Suffix_50pct",
        "R62_FivePara_Contig_62pct",
        "R75_SixPara_Contig_75pct",
        "R100_FullRewrite_100pct",
    ]
    disp_keys = [
        "R25_TwoPara_Dispersed_25pct",
        "R50_FourPara_Interior_50pct",
        "R50_FourPara_Alternating_50pct",
    ]
    cx = np.asarray([100.0 * float(reg_map[k]["empirical_true_ai_sent_share"]) for k in contig_keys])
    cy = np.asarray([100.0 * float(reg_map[k]["holocadence_doc_auroc_vs_prellm"]) for k in contig_keys])
    order_c = np.argsort(cx)
    cx, cy = cx[order_c], cy[order_c]

    dx = np.asarray([100.0 * float(reg_map[k]["empirical_true_ai_sent_share"]) for k in disp_keys])
    dy = np.asarray([100.0 * float(reg_map[k]["holocadence_doc_auroc_vs_prellm"]) for k in disp_keys])

    hlx, = ax_a.plot(
        cx,
        np.full_like(cx, 50.0),
        color=C_STEEL,
        linestyle="--",
        linewidth=1.15,
        marker="s",
        markersize=2.8,
        markerfacecolor=C_STEEL_FILL,
        markeredgecolor=C_STEEL_EDGE,
        label="Lexical (0.0 hits)",
        zorder=3,
    )
    hc, = ax_a.plot(cx, cy, color=C_OCHRE, linewidth=1.45, marker="D", markersize=3.5, label="Contig. 1D", zorder=4)
    hd, = ax_a.plot(dx, dy, linestyle="none", marker="o", markersize=3.8, color=C_INDIGO, label="Dispersed 1D", zorder=5)
    fpr5 = 100.0 * float(q4["headline_findings"]["prellm_0pct_fpr_5pct_cutoff"])
    fpr1 = 100.0 * float(q4["headline_findings"]["prellm_0pct_fpr_1pct_cutoff"])
    ax_a.text(98.0, 52.4, f"Pre-LLM FPR: {fpr5:.2f}% (5%), {fpr1:.2f}% (1%)", fontsize=7.0, ha="right", va="bottom", color=C_INDIGO)
    ax_a.set_xlim(4, 104)
    ax_a.set_xticks([10, 25, 50, 75, 100])
    ax_a.set_ylim(46, 103)
    ax_a.set_yticks([50, 65, 80, 95])
    ax_a.set_title("Qwen4 12-regime doc AUROC", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Empirical rewritten sentence share (%)")
    ax_a.set_ylabel("Doc AUROC vs pre-LLM (%)")
    ax_a.legend(handles=[hc, hd, hlx], loc="upper left", frameon=False, handlelength=1.1, borderaxespad=0.18)

    b_rows = [
        ("R12_SinglePara_12pct", "12% 1-para"),
        ("R25_TwoPara_Dispersed_25pct", "25% Disp."),
        ("R25_TwoPara_Contig_25pct", "25% Contig."),
        ("R37_ThreePara_Contig_37pct", "38% 3-para"),
        ("R50_FourPara_Alternating_50pct", "50% Altern."),
        ("R50_FourPara_Interior_50pct", "50% Sandw."),
        ("R62_FivePara_Contig_62pct", "63% 5-para"),
        ("R75_SixPara_Contig_75pct", "75% 6-para"),
    ]
    f1_w16 = [100.0 * float(reg_map[k]["sent_f1_by_window_preset"]["w16_section_min_reliable"]) for k, _ in b_rows]
    f1_w6 = [100.0 * float(reg_map[k]["sent_f1_by_window_preset"]["w6_paragraph_scale"]) for k, _ in b_rows]
    yb = np.arange(len(b_rows))
    for yi, v16, v6 in zip(yb, f1_w16, f1_w6):
        ax_b.plot([v16, v6], [yi, yi], color=C_MUTED, linewidth=1.00, zorder=2)
    hw16, = ax_b.plot(f1_w16, yb, linestyle="none", marker="o", markersize=3.4, color=C_INDIGO, label="W=16 (16/4)", zorder=3)
    hw6, = ax_b.plot(f1_w6, yb, linestyle="none", marker="D", markersize=3.5, color=C_OCHRE, label="W=6 (6/2)", zorder=4)
    ax_b.text(f1_w6[0] + 2.4, 0, "4.5×", va="center", ha="left", fontsize=7.0, color=C_OCHRE, fontweight="bold")
    ax_b.text(f1_w6[1] + 2.4, 1, "4.3×", va="center", ha="left", fontsize=7.0, color=C_OCHRE, fontweight="bold")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[1] for x in b_rows])
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 84)
    ax_b.set_xticks([0, 20, 40, 60, 80])
    ax_b.set_ylim(len(b_rows) - 0.35, -1.85)
    ax_b.set_title("Window-scale matching F1 jump", pad=5.0, fontweight="bold")
    ax_b.set_xlabel("Sentence localization F1 (%)")
    ax_b.legend(handles=[hw16, hw6], loc="upper left", ncol=2, frameon=False, handlelength=0.95, columnspacing=0.55, borderaxespad=0.15)

    c_rows = [
        ("R50_FourPara_Alternating_50pct", "50% Alt (K=7)"),
        ("R25_TwoPara_Dispersed_25pct", "25% Disp (K=4)"),
        ("R37_ThreePara_Contig_37pct", "38% 3-p (K=2)"),
        ("R12_SinglePara_12pct", "12% 1-p (K=2)"),
        ("R25_TwoPara_Contig_25pct", "25% 2-p (K=2)"),
        ("R50_FourPara_Interior_50pct", "50% Sand (K=2)"),
        ("R62_FivePara_Contig_62pct", "63% 5-p (K=2)"),
        ("R75_SixPara_Contig_75pct", "75% 6-p (K=2)"),
    ]
    mae_top1 = [float(reg_map[k]["switch_boundary_localization"]["top1_haar_mae_sents"]) for k, _ in c_rows]
    mae_nms = [float(reg_map[k]["switch_boundary_localization"]["topk_joint_haar_grad_nms_mae_sents"]) for k, _ in c_rows]
    yc = np.arange(len(c_rows))
    for yi, m1, mn in zip(yc, mae_top1, mae_nms):
        ax_c.plot([mn, m1], [yi, yi], color=C_MUTED, linewidth=1.00, zorder=2)
    ht1, = ax_c.plot(mae_top1, yc, linestyle="none", marker="o", markersize=3.4, color=C_INDIGO, label="Top-1 Haar", zorder=3)
    hnms, = ax_c.plot(mae_nms, yc, linestyle="none", marker="D", markersize=3.5, color=C_OCHRE, label="Top-K NMS", zorder=4)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([x[1] for x in c_rows])
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.4, 16.8)
    ax_c.set_xticks([0, 4, 8, 12, 16])
    ax_c.set_ylim(len(c_rows) - 0.35, -1.85)
    ax_c.set_title("Multi-switch boundary MAE (K≥2)", pad=5.0, fontweight="bold")
    ax_c.set_xlabel("Boundary MAE (sentences)")
    ax_c.legend(handles=[hnms, ht1], loc="upper left", ncol=2, frameon=False, handlelength=0.95, columnspacing=0.55, borderaxespad=0.15)

    d_rows = [
        ("PromptStyle", "standard_scholarly", "Std. Prompt"),
        ("PromptStyle", "stealth_nobuzz", "Stealth Prompt"),
        ("Discipline", "PhysEng", "Phys/Eng"),
        ("Discipline", "EconSoc", "Econ/Soc"),
        ("Discipline", "CompAI", "Comp/AI"),
        ("Discipline", "EcoEnv", "Eco/Env"),
        ("Discipline", "BioMed", "BioMed"),
        ("Discipline", "EarthHydro", "Earth/Hydro"),
    ]
    doc_auc_d = [100.0 * float(st_map[(ax_k, v_k)]["hybrid_25_50pct_doc_auroc"]) for ax_k, v_k, _ in d_rows]
    sent_auc_d = [100.0 * float(st_map[(ax_k, v_k)]["hybrid_25_50pct_parafused_sent_auroc"]) for ax_k, v_k, _ in d_rows]
    yd = np.arange(len(d_rows))
    ax_d.axvline(50.0, color=C_MUTED, linestyle="--", linewidth=0.68)
    ax_d.axhline(1.5, color=C_MUTED, linestyle=":", linewidth=0.65)
    for yi, vd, vs in zip(yd, doc_auc_d, sent_auc_d):
        ax_d.plot([vd, vs], [yi, yi], color=C_MUTED, linewidth=1.05, zorder=2)
    hdd, = ax_d.plot(doc_auc_d, yd, linestyle="none", marker="o", markersize=3.4, color=C_INDIGO, label="Doc AUROC", zorder=3)
    hds, = ax_d.plot(sent_auc_d, yd, linestyle="none", marker="D", markersize=3.5, color=C_OCHRE, label="Para-sent", zorder=4)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[2] for x in d_rows])
    ax_d.invert_yaxis()
    ax_d.set_xlim(47, 81)
    ax_d.set_xticks([50, 60, 70, 80])
    ax_d.set_ylim(len(d_rows) - 0.35, -1.85)
    ax_d.set_title("Prompt & 6-field invariance", pad=5.0, fontweight="bold")
    ax_d.set_xlabel("25–50% hybrid AUROC (%)")
    ax_d.legend(handles=[hdd, hds], loc="upper left", ncol=2, frameon=False, handlelength=0.95, columnspacing=0.55, borderaxespad=0.15)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.518, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_S6")


def main() -> None:
    s1 = build_figure_s1()
    s2 = build_figure_s2()
    s3 = build_figure_s3()
    s4 = build_figure_s4()
    s5 = build_figure_s5()
    s6 = build_figure_s6()
    print("COMPILED_CONSOLIDATED_SUPP_FIGURES:", [str(x[0].name) for x in (s1, s2, s3, s4, s5, s6)])


if __name__ == "__main__":
    main()
