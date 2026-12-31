"""SpecPlot — Interactive Streamlit app for lab calibration curves and kinetics."""

from __future__ import annotations

import io
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from specplot_core import fit_kinetics_orders, fit_linear, solve_unknown_concentration

st.set_page_config(page_title="SpecPlot", page_icon="📈", layout="wide")

LABELS = {
    "English": {
        "title": "SpecPlot — Lab Data & Calibration Toolkit",
        "subtitle": "Turn raw CSV lab measurements into clean calibration curves, kinetics fits, and report-ready figures.",
        "cal_title": "Calibration Curve (Beer–Lambert)",
        "cal_x": "Concentration",
        "cal_y": "Absorbance",
        "res_title": "Residuals",
        "kin_title": "Best-Fit Kinetics Plot",
        "kin_x": "Time",
    },
    "Arabic (العربية)": {
        "title": "SpecPlot — أداة تحليل بيانات المعمل ومنحنيات المعايرة",
        "subtitle": "حوّل ملفات CSV الخاصة بالمعمل إلى منحنيات معايرة وحسابات حركية التفاعلات جاهزة للتقارير.",
        "cal_title": "Calibration Curve / منحنى المعايرة",
        "cal_x": "Concentration / التركيز",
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
    mode = st.sidebar.radio("Analysis Mode", ["Calibration Curve", "Chemical Kinetics"])

    st.title(txt["title"])
    st.caption(txt["subtitle"])

    uploaded = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

    if mode == "Calibration Curve":
        df = pd.read_csv(uploaded) if uploaded is not None else pd.read_csv(DATA_DIR / "calibration_sample.csv")
        if uploaded is None:
            st.info("Using built-in sample dataset (`sample_data/calibration_sample.csv`).")

        cols = list(df.columns)
        c1, c2 = st.columns(2)
        x_col = c1.selectbox("X Column (Concentration)", cols, index=0)
        y_col = c2.selectbox("Y Column (Absorbance / Signal)", cols, index=min(1, len(cols) - 1))

        fit = fit_linear(df[x_col].to_numpy(), df[y_col].to_numpy())
        m1, m2, m3 = st.columns(3)
        m1.metric("Slope (m)", f"{fit.slope:.5f} ± {fit.slope_se:.5f}")
        m2.metric("Intercept (b)", f"{fit.intercept:.5f} ± {fit.intercept_se:.5f}")
        m3.metric("R²", f"{fit.r_squared:.6f}")

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.2), gridspec_kw={"height_ratios": [3, 1.2]}, sharex=True)
        x_vals = df[x_col].to_numpy(dtype=float)
        y_vals = df[y_col].to_numpy(dtype=float)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 200)

        ax1.scatter(x_vals, y_vals, color="#0f766e", s=55, zorder=3, label="Measured data")
        ax1.plot(x_line, fit.slope * x_line + fit.intercept, color="#0f172a", lw=2, label=f"y = {fit.slope:.4f}x + {fit.intercept:.4f} (R²={fit.r_squared:.5f})")
        ax1.set_title(txt["cal_title"], fontsize=13, fontweight="bold")
        ax1.set_ylabel(txt["cal_y"])
        ax1.grid(alpha=0.25)
        ax1.legend()

        ax2.axhline(0, color="#64748b", lw=1, ls="--")
        ax2.scatter(x_vals, fit.residuals, color="#dc2626", s=40)
        ax2.set_xlabel(txt["cal_x"])
        ax2.set_ylabel(txt["res_title"])
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)

        st.subheader("Unknown Sample Calculator")
        unknown_y = st.number_input("Measured Absorbance / Signal", value=float(np.mean(y_vals)), format="%.4f")
        st.success(f"Estimated Concentration: **{solve_unknown_concentration(fit, unknown_y):.4f}**")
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
        st.dataframe(summary[["Order", "Equation", "Rate Constant (k)", "Intercept", "R^2"]], use_container_width=True)

        best = summary.iloc[0]
        fit = best["fit"]
        y_data = best["y_data"]
        t_vals = df[t_col].to_numpy(dtype=float)

        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        t_line = np.linspace(t_vals.min(), t_vals.max(), 200)
        ax.scatter(t_vals, y_data, color="#2563eb", s=55, zorder=3, label="Data")
        ax.plot(t_line, fit.slope * t_line + fit.intercept, color="#0f172a", lw=2, label=f"{best['Order']} (R²={best['R^2']:.5f})")
        ax.set_title(f"{txt['kin_title']}: {best['Order']}", fontsize=13, fontweight="bold")
        ax.set_xlabel(txt["kin_x"])
        ax.set_ylabel(best["Y_Label"])
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)

    d1, d2 = st.columns(2)
    d1.download_button("Download PNG (300 DPI)", fig_to_bytes(fig, "png"), file_name="specplot_figure.png", mime="image/png")
    d2.download_button("Download PDF (Vector)", fig_to_bytes(fig, "pdf"), file_name="specplot_figure.pdf", mime="image/pdf")


if __name__ == "__main__":
    main()
