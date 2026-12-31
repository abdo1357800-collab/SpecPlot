# SpecPlot

A lightweight, open-source Python & Streamlit toolkit for chemistry and science students to turn raw CSV lab measurements into publication-ready **calibration curves**, **chemical kinetics fits**, and **residual/error analysis**—with bilingual **English / Arabic** plot labels and one-click PNG/PDF export.

## Features
- **Calibration Curve Fitting (Beer–Lambert):** Linear regression ($y = mx + b$), Slope, Intercept, $R^2$, standard errors, residual plot, and unknown sample calculator.
- **Chemical Kinetics Comparison:** Compares 0th, 1st, and 2nd order integrated rate laws ranked by $R^2$.
- **Bilingual Labels:** Switch between English and Arabic axis/title labels.
- **Report-Ready Export:** Download 300 DPI PNG or vector PDF figures.

## Quickstart
```bash
git clone [https://github.com/](https://github.com/)<your-username>/SpecPlot.git
cd SpecPlot
pip install -r requirements.txt
streamlit run app.py
