"""SpecPlot — Interactive Streamlit app for lab calibration curves, standard addition, and kinetics."""

from __future__ import annotations

import io
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from specplot_core import (
    fit_kinetics_orders,
    fit_linear,
    solve_standard_addition,
    solve_unknown_concentration,
)

st.set_page_config(page_title="SpecPlot", page_icon="📈", layout="wide")

LABELS = {
    "English": {
        "title": "SpecPlot — Lab Data & Calibration Toolkit",
        "subtitle": "Calibration curves, standard addition, kinetics fits, LOD/LOQ, and report-ready exports.",
        "cal_title": "Calibration Curve (Beer–Lambert)",
        "std_title": "Standard Addition Curve",
        "cal_x": "Concentration",
        "std_x": "Added Standard Concentration",
        "cal_y": "Absorbance / Signal",
        "res_title": "Residuals",
        "kin_title": "Best-Fit Kinetics Plot",
        "kin_x": "Time",
    },
    "Arabic (العربية)": {
        "title": "SpecPlot — أداة تحليل بيانات المعمل ومنحنيات المعايرة",
        "subtitle": "منحنيات معايرة، إضافة قياسية، حركية التفاعلات، وحد الكشف LOD/LOQ مع تصدير جاهز للتقارير.",
        "cal_title": "Calibration Curve / منحنى المعايرة",
        "std_title": "Standard Addition / الإضافة القياسية",
        "cal_x": "Concentration / التركيز",
        "std_x": "Added Standard / التركيز المضاف",
        "cal_y": "Absorbance / الامتصاص",
        "res_title": "Residuals / البواقي",
        "kin_title": "Best-Fit Kinetics / أنسب رتبة تفاعل",
        "kin_x": "Time / الزمن",
    },
}

DATA_DIR = Path(__file__).parent / "sample_data"


def fig_to_bytes(fig: plt.Figure, fmt: str) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=300, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def main() -> None:
    lang = st.sidebar.selectbox("Label Language / لغة التسميات", list(LABELS.keys()))
    txt = LABELS[lang]
    mode = st.sidebar.radio(
        "Analysis Mode",
        ["Calibration Curve", "Standard Addition", "Chemical Kinetics"],
    )

    st.sidebar.markdown("---")
    point_color = st.sidebar.color_picker("Data Point Color", "#0f766e")
    show_grid = st.sidebar.checkbox("Show Grid", value=True)
    x_unit = st.sidebar.text_input("X Unit (optional)", placeholder="e.g. mg/L or s")
    y_unit = st.sidebar.text_input("Y Unit (optional)", placeholder="e.g. AU or mol/L")

    st.title(txt["title"])
    st.caption(txt["subtitle"])

    uploaded = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    report_df = None

    if mode in ("Calibration Curve", "Standard Addition"):
        df = pd.read_csv(uploaded) if uploaded is not None else pd.read_csv(DATA_DIR / "calibration_sample.csv")
        if uploaded is None:
            st.info("Using built-in sample dataset (`sample_data/calibration_sample.csv`).")

        cols = list(df.columns)
        c1, c2 = st.columns(2)
        x_col = c1.selectbox("X Column (Concentration)", cols, index=0)
        y_col = c2.selectbox("Y Column (Absorbance / Signal)", cols, index=min(1, len(cols) - 1))

        x_vals = df[x_col].to_numpy(dtype=float)
        y_vals = df[y_col].to_numpy(dtype=float)
        fit = fit_linear(x_vals, y_vals)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Slope (m)", f"{fit.slope:.4f} ± {fit.slope_se:.4f}")
        m2.metric("Intercept (b)", f"{fit.intercept:.4f} ± {fit.intercept_se:.4f}")
        m3.metric("R²", f"{fit.r_squared:.6f}")
        m4.metric("LOD", f"{fit.lod:.4f}")
        m5.metric("LOQ", f"{fit.loq:.4f}")

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.8, 6.2), gridspec_kw={"height_ratios": [3, 1.2]}, sharex=True)

        if mode == "Standard Addition":
            x_min = -solve_standard_addition(fit) * 1.15 if fit.slope != 0 else x_vals.min()
            x_line = np.linspace(min(x_min, x_vals.min()), x_vals.max(), 250)
            ax1.axvline(0, color="#94a3b8", lw=1, ls=":")
            ax1.axhline(0, color="#94a3b8", lw=1, ls=":")
            plot_title = txt["std_title"]
            x_label = f"{txt['std_x']} ({x_unit})" if x_unit else txt["std_x"]
        else:
            x_line = np.linspace(x_vals.min(), x_vals.max(), 200)
            plot_title = txt["cal_title"]
            x_label = f"{txt['cal_x']} ({x_unit})" if x_unit else txt["cal_x"]

        y_label = f"{txt['cal_y']} ({y_unit})" if y_unit else txt["cal_y"]

        ax1.scatter(x_vals, y_vals, color=point_color, s=60, zorder=3, label="Measured data")
        ax1.plot(
            x_line,
            fit.slope * x_line + fit.intercept,
            color="#0f172a",
            lw=2,
            label=f"y = {fit.slope:.4f}x + {fit.intercept:.4f} (R²={fit.r_squared:.5f})",
        )
        ax1.set_title(plot_title, fontsize=13, fontweight="bold")
        ax1.set_ylabel(y_label)
        if show_grid:
            ax1.grid(alpha=0.25)
        ax1.legend()

        ax2.axhline(0, color="#64748b", lw=1, ls="--")
        ax2.scatter(x_vals, fit.residuals, color="#dc2626", s=40)
        ax2.set_xlabel(x_label)
        ax2.set_ylabel(txt["res_title"])
        if show_grid:
            ax2.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)

        report_df = pd.DataFrame(
            {
                x_col: x_vals,
                y_col: y_vals,
                "predicted_y": fit.y_pred,
                "residual": fit.residuals,
            }
        )

        if mode == "Calibration Curve":
            st.subheader("Unknown Sample Calculator")
            unknown_y = st.number_input("Measured Absorbance / Signal", value=float(np.mean(y_vals)), format="%.4f")
            st.success(f"Estimated Concentration: **{solve_unknown_concentration(fit, unknown_y):.4f}** {x_unit}")
        else:
            cx = solve_standard_addition(fit)
            st.success(f"Unknown Sample Concentration (|x-intercept| = |b/m|): **{cx:.4f}** {x_unit}")

    else:
        df = pd.read_csv(uploaded) if uploaded is not None else pd.read_csv(DATA_DIR / "kinetics_sample.csv")
        if uploaded is None:
            st.info("Using built-in sample dataset (`sample_data/kinetics_sample.csv`).")

        cols = list(df.columns)
        c1, c2 = st.columns(2)
        t_col = c1.selectbox("Time Column", cols, index=0)
        c_col = c2.selectbox("Concentration Column", cols, index=min(1, len(cols) - 1))

        summary = fit_kinetics_orders(df[t_col].to_numpy(), df[c_col].to_numpy())
        st.subheader("Reaction Order Comparison")
        st.dataframe(
            summary[["Order", "Equation", "Rate Constant (k)", "Half-Life (t½)", "Intercept", "R^2"]],
            use_container_width=True,
        )

        best = summary.iloc[0]
        fit = best["fit"]
        y_data = best["y_data"]
        t_vals = df[t_col].to_numpy(dtype=float)

        fig, ax = plt.subplots(figsize=(7.8, 4.8))
        t_line = np.linspace(t_vals.min(), t_vals.max(), 200)
        x_label = f"{txt['kin_x']} ({x_unit})" if x_unit else txt["kin_x"]
        ax.scatter(t_vals, y_data, color=point_color, s=60, zorder=3, label="Data")
        ax.plot(t_line, fit.slope * t_line + fit.intercept, color="#0f172a", lw=2, label=f"{best['Order']} (R²={best['R^2']:.5f})")
        ax.set_title(f"{txt['kin_title']}: {best['Order']}", fontsize=13, fontweight="bold")
        ax.set_xlabel(x_label)
        ax.set_ylabel(best["Y_Label"])
        if show_grid:
            ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)

        report_df = summary[["Order", "Equation", "Rate Constant (k)", "Half-Life (t½)", "Intercept", "R^2"]]

    d1, d2, d3 = st.columns(3)
    d1.download_button("Download PNG (300 DPI)", fig_to_bytes(fig, "png"), file_name="specplot_figure.png", mime="image/png")
    d2.download_button("Download PDF (Vector)", fig_to_bytes(fig, "pdf"), file_name="specplot_figure.pdf", mime="application/pdf")
    if report_df is not None:
        d3.download_button(
            "Download Report CSV",
            report_df.to_csv(index=False).encode("utf-8"),
            file_name="specplot_report.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
