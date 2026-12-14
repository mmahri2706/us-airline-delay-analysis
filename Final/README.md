# Final Project: U.S. Airline Delay Explorer (Shiny for Python)

**Author:** Mahri Mammetmyradova (individual project)
**App file:** `Mammetmyradova_Final.py`

An interactive Shiny for Python app built on my semester project about airline arrival delays at
20 major U.S. airports, January 2022 – July 2026 (BTS on-time and delay-cause data,
13,472 airline–airport–month records).

## How to run

From inside this `Final` folder:

```bash
python -m pip install -r requirements.txt
shiny run Mammetmyradova_Final.py
```

Then open **http://127.0.0.1:8000** in a browser. The app needs Python 3.9 or newer. Startup takes
about 10–20 seconds while the models are fitted. The data file `BTS_top20_airline.xlsx` is
included in this folder. The app also finds it in the repository root.

## What's in the app

| Tab | Contents |
|---|---|
| **Overview** (first tab) | Project description, research questions, data summary, key findings, and live KPI boxes that follow the filters |
| **Visualizations** | 6 charts: monthly trend, seasonal pattern, airport comparison, delay causes by airport, airline comparison, airport × month heatmap |
| **Tables** | Summary table (group by airport / airline / year / month / season) and an interactive, filterable data snapshot with CSV download |
| **Models** | (1) Binomial GLM regression with a prediction tool, odds-ratio table, and full model summary; (2) K-means clustering with PCA map; (3) SARIMA / Holt-Winters forecasting with a 2026 back-test |

## Reactive widgets

Sidebar (Overview, Visualizations, Tables): airport selector (+ select all / clear), airline selector,
date-range slider, measure (delay rate or minutes per delayed flight), low-sample filter.
Tables: group-by selector, column filters, CSV download.
Models: airport, airline (updates to the airlines that fly there), month, and year for the regression;
k slider and feature checkboxes for clustering; series, model, and horizon for forecasting.

## Models (from Model Building Parts 1 and 2)

* **Binomial GLM:** `delay_rate ~ airport + airline + month + year`, weighted by arriving flights,
  quasi-binomial standard errors. Trained on 2022–2025, tested on Jan–Jul 2026, then refit on all records.
* **K-means:** airports clustered on standardized delays per 100 arriving flights by cause (default k = 3).
* **Forecasting:** SARIMA(1,0,0)(0,1,1)12 (final model) compared with Holt-Winters and simple seasonal benchmarks.
