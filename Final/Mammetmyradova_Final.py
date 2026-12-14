"""
Mammetmyradova_Final.py
U.S. Airline Delay Explorer: Shiny for Python app
Author: Mahri Mammetmyradova (individual project)

Data: Bureau of Transportation Statistics (BTS) airline on-time and delay-cause data,
20 major U.S. airports, January 2022 - July 2026 (BTS_top20_airline.xlsx).

Run from this folder:
    python -m pip install -r requirements.txt
    shiny run Mammetmyradova_Final.py
then open http://127.0.0.1:8000 in a browser.
"""

from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

from shiny import App, reactive, render, ui

# --------------------------------------------------------------------------------------
# 1. Load data (looks in this folder first, then the repository root)
# --------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_CANDIDATES = [HERE / "BTS_top20_airline.xlsx", HERE.parent / "BTS_top20_airline.xlsx",
                   Path.cwd() / "BTS_top20_airline.xlsx"]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.exists()), None)
if DATA_PATH is None:
    raise FileNotFoundError("BTS_top20_airline.xlsx not found. Put it in the Final folder "
                            "or in the repository root.")

df = pd.read_excel(DATA_PATH)
df["date"] = pd.to_datetime(df[["year", "month"]].assign(day=1))
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
df["season"] = df.month.map(SEASON)

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
AIRPORTS = sorted(df.airport.unique())
AIRPORT_NAMES = df.drop_duplicates("airport").set_index("airport").airport_name.to_dict()
CARRIERS = df.groupby("carrier_name").arr_flights.sum().sort_values(ascending=False).index.tolist()
DATE_MIN, DATE_MAX = df.date.min().date(), df.date.max().date()

CAUSES_CT = {"carrier_ct": "Carrier", "weather_ct": "Weather", "nas_ct": "NAS",
             "security_ct": "Security", "late_aircraft_ct": "Late aircraft"}
CAUSE_COLORS = {"Carrier": "#E08A2E", "Weather": "#3C9D5D", "NAS": "#2E6F9E",
                "Security": "#8A8A8A", "Late aircraft": "#C0392B"}
BLUE, ORANGE, GREEN, GRAY, RED = "#2E6F9E", "#E08A2E", "#3C9D5D", "#8A8A8A", "#C0392B"
CLUSTER_COLORS = ["#C0392B", "#2E6F9E", "#3C9D5D", "#E08A2E", "#7D3C98", "#17A589"]

plt.rcParams.update({"figure.dpi": 100, "axes.titleweight": "bold", "axes.titlesize": 12,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})

METRICS = {"rate": "Delay rate (% of arriving flights 15+ min late)",
           "minutes": "Average minutes per delayed flight"}


def metric_by(d, keys, metric):
    """Flight-weighted metric for each group (never a simple average of rates)."""
    g = d.groupby(keys)[["arr_flights", "arr_del15", "arr_delay"]].sum()
    if metric == "rate":
        return g.arr_del15 / g.arr_flights * 100
    return g.arr_delay / g.arr_del15.replace(0, np.nan)


def metric_label(metric):
    return "Delayed flights (%)" if metric == "rate" else "Minutes per delayed flight"


# --------------------------------------------------------------------------------------
# 2. Model 1: binomial GLM of delay rates (same specification as Model Building Part 2)
# --------------------------------------------------------------------------------------
reg = df[df.low_sample_flag == 0].copy()
FORMULA = "delay_rate ~ C(airport) + C(carrier_name) + C(month) + year"

train, test = reg[reg.year <= 2025], reg[reg.year == 2026]
glm_train = smf.glm(FORMULA, train, family=sm.families.Binomial(),
                    var_weights=train.arr_flights).fit(scale="X2")


def w_mae(y, p, w):
    return np.average(np.abs(y - p), weights=w) * 100


baseline_rate = np.average(train.delay_rate, weights=train.arr_flights)
GLM_TEST_MAE = w_mae(test.delay_rate, glm_train.predict(test), test.arr_flights)
BASE_TEST_MAE = w_mae(test.delay_rate, baseline_rate, test.arr_flights)

glm = smf.glm(FORMULA, reg, family=sm.families.Binomial(), var_weights=reg.arr_flights).fit(scale="X2")
GLM_DEV_EXPLAINED = 1 - glm.deviance / glm.null_deviance
GLM_SUMMARY_TEXT = str(glm.summary())


def clean_term(t):
    if t == "Intercept":
        return (f"Intercept (reference: {sorted(reg.airport.unique())[0]}, "
                f"{sorted(reg.carrier_name.unique())[0]}, January)")
    if t == "year":
        return "Year (trend, per year)"
    for prefix, label in [("C(airport)[T.", "Airport: "), ("C(carrier_name)[T.", "Airline: "),
                          ("C(month)[T.", "Month: ")]:
        if t.startswith(prefix):
            v = t[len(prefix):-1]
            return label + (MONTHS[int(v) - 1] if label == "Month: " else v)
    return t


ci = glm.conf_int()
COEF_TABLE = pd.DataFrame({
    "Term": [clean_term(t) for t in glm.params.index],
    "Coefficient (log-odds)": glm.params.values.round(3),
    "Odds ratio": np.exp(glm.params.values).round(3),
    "OR 95% CI low": np.exp(ci[0].values).round(3),
    "OR 95% CI high": np.exp(ci[1].values).round(3),
    "p-value": glm.pvalues.values,
})
COEF_TABLE["p-value"] = COEF_TABLE["p-value"].map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")


def adjusted(var, levels):
    """Average model prediction when every record is set to one level of `var`."""
    out = []
    for lv in levels:
        tmp = reg.copy()
        tmp[var] = lv
        out.append(np.average(glm.predict(tmp), weights=reg.arr_flights) * 100)
    return pd.Series(out, index=levels)


ADJ_MONTH = adjusted("month", list(range(1, 13)))
ADJ_AIRPORT = adjusted("airport", AIRPORTS).sort_values()
OVERALL_RATE = np.average(reg.delay_rate, weights=reg.arr_flights) * 100

# --------------------------------------------------------------------------------------
# 3. Model 2: K-means clustering of airports (delays per 100 arriving flights)
# --------------------------------------------------------------------------------------
_ap = df.groupby("airport")[list(CAUSES_CT) + ["arr_flights", "arr_del15"]].sum()
CLUSTER_FEATS = (_ap[list(CAUSES_CT)].div(_ap.arr_flights, axis=0) * 100).rename(columns=CAUSES_CT)
AIRPORT_DELAY = _ap.arr_del15 / _ap.arr_flights * 100
FEATURE_CHOICES = list(CAUSES_CT.values())
DEFAULT_FEATURES = ["Carrier", "Weather", "NAS", "Late aircraft"]

# --------------------------------------------------------------------------------------
# 4. Model 3: forecasting monthly delay rates
# --------------------------------------------------------------------------------------
FC_MODELS = {
    "sarima": "SARIMA(1,0,0)(0,1,1)12 (Part 2 final model)",
    "calendar": "Average of each calendar month (simple benchmark)",
    "hw": "Holt-Winters, additive trend (Part 1 model)",
    "hw_damped": "Holt-Winters, damped trend",
    "naive": "Seasonal naive (same month last year)",
}


def monthly_series(scope):
    d = df if scope == "ALL" else df[df.airport == scope]
    m = d.groupby("date")[["arr_flights", "arr_del15"]].sum()
    return (m.arr_del15 / m.arr_flights * 100).asfreq("MS")


def run_forecast(series, model, h):
    """Return (point forecast, 80% interval, 95% interval); intervals only for SARIMA."""
    idx = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(), periods=h, freq="MS")
    if model == "sarima":
        fit = SARIMAX(series, order=(1, 0, 0), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
        p = fit.get_forecast(h)
        return p.predicted_mean, p.conf_int(alpha=0.20), p.conf_int(alpha=0.05)
    if model == "calendar":
        hist = series.groupby(series.index.month).mean()
        return pd.Series(hist.loc[idx.month].values, index=idx), None, None
    if model == "naive":
        last = series[-12:]
        vals = [last[last.index.month == m].iloc[0] for m in idx.month]
        return pd.Series(vals, index=idx), None, None
    fit = ExponentialSmoothing(series, trend="add", damped_trend=(model == "hw_damped"),
                               seasonal="add", seasonal_periods=12,
                               initialization_method="estimated").fit()
    return fit.forecast(h), None, None


# --------------------------------------------------------------------------------------
# 5. User interface
# --------------------------------------------------------------------------------------
def card(title, *body, height=None):
    return ui.card(ui.card_header(title), *body, full_screen=True, height=height)


overview_panel = ui.nav_panel(
    "Overview",
    ui.layout_columns(
        ui.value_box("Records in current filter", ui.output_text("kpi_records"), theme="primary"),
        ui.value_box("Arriving flights", ui.output_text("kpi_flights"), theme="secondary"),
        ui.value_box("Flight-weighted delay rate", ui.output_text("kpi_rate"), theme="danger"),
        ui.value_box("Minutes per delayed flight", ui.output_text("kpi_minutes"), theme="warning"),
        fill=False,
    ),
    ui.layout_columns(
        ui.card(
            ui.card_header("About this project"),
            ui.markdown(f"""
This app summarizes my semester project on **airline arrival delays at 20 major U.S. airports**
from **January 2022 to July 2026**. A flight counts as *delayed* when it arrives 15 or more
minutes late, so the **delay rate** is the share of arriving flights that were delayed.
All rates in this app are **flight-weighted**: busy airline–airport pairs count more than
pairs with only a few flights.

**Research questions**

1. **What is related to delay rates?** Binomial GLM (regression) with airport, airline, month and year.
2. **Which airports have similar delay patterns?** K-means clustering on delays per 100 flights.
3. **Can past delay rates predict future months?** SARIMA and Holt-Winters forecasts compared with simple benchmarks.

**Data.** U.S. Bureau of Transportation Statistics (BTS) airline on-time and delay-cause
statistics, cleaned into one workbook with **{len(df):,} airline–airport–month records**,
**{df.airport.nunique()} airports**, **{df.carrier_name.nunique()} airline reporting groups**,
**{df.date.nunique()} months**, and {df.shape[1] - 2} variables. Records with fewer than 20
arriving flights ({int(df.low_sample_flag.sum())} rows, about 0.03% of flights) are flagged as
low-sample, because their rates are mostly noise. They can be dropped with the sidebar filter.
"""),
        ),
        ui.card(
            ui.card_header("How to use this app"),
            ui.markdown("""
* **Sidebar filters** (airports, airlines, date range, measure, low-sample records) update
  the numbers on this page and everything on the **Visualizations** and **Tables** tabs.
* **Visualizations:** six charts covering trends, seasonality, airports, airlines, delay causes, and an airport-by-month heatmap.
* **Tables:** a summary table you can group in different ways, plus an interactive,
  filterable snapshot of the records (downloadable as CSV).
* **Models:** the three models, each with its own controls. The regression includes a full model summary.

**Key findings**

* **Season matters most.** June and July have the highest adjusted delay rates (about 25–26%);
  September–November the lowest (about 16–17%).
* **Congested airports stay high even after controls:** SFO, EWR, LGA, BOS and DCA.
* **Three airport groups:** a weather-exposed group (DFW, DTW, MSP), a hub group, and a
  higher carrier/late-aircraft group.
* **Seasonal shape is predictable, but the trend is not.** A calendar-month average and SARIMA
  forecast 2026 within about 1 point; the Part 1 Holt-Winters model was off by about 4.
"""),
        ),
        col_widths=[6, 6],
    ),
)

viz_panel = ui.nav_panel(
    "Visualizations",
    ui.layout_columns(
        card("1. Monthly trend", ui.output_plot("plot_trend", height="340px")),
        card("2. Seasonal pattern by calendar month", ui.output_plot("plot_season", height="340px")),
        col_widths=[7, 5],
    ),
    ui.layout_columns(
        card("3. Airport comparison", ui.output_plot("plot_airports", height="430px")),
        card("4. Delay causes by airport (delays per 100 arriving flights)",
             ui.output_plot("plot_causes", height="430px")),
        col_widths=[5, 7],
    ),
    ui.layout_columns(
        card("5. Airline comparison (12 largest airlines in the filter)",
             ui.output_plot("plot_carriers", height="400px")),
        card("6. Heatmap: airport × calendar month", ui.output_plot("plot_heatmap", height="400px")),
        col_widths=[5, 7],
    ),
)

tables_panel = ui.nav_panel(
    "Tables",
    ui.card(
        ui.card_header(
            ui.div(
                ui.span("Summary table"),
                ui.input_radio_buttons("group_by", None,
                                       {"airport": "By airport", "carrier_name": "By airline",
                                        "year": "By year", "month": "By calendar month",
                                        "season": "By season"},
                                       selected="airport", inline=True),
                class_="d-flex justify-content-between align-items-center flex-wrap gap-2",
            )
        ),
        ui.output_data_frame("summary_table"),
        ui.p("Rates are flight-weighted. Cause columns are delays per 100 arriving flights. "
             "Click a column header to sort.", class_="text-muted small"),
    ),
    ui.card(
        ui.card_header(
            ui.div(
                ui.span("Data snapshot: records in the current filter (type in the boxes under each header to filter)"),
                ui.download_button("download_csv", "Download CSV", class_="btn-sm btn-outline-primary"),
                class_="d-flex justify-content-between align-items-center flex-wrap gap-2",
            )
        ),
        ui.output_data_frame("data_table"),
        full_screen=True,
    ),
)

regression_tab = ui.nav_panel(
    "Regression (GLM)",
    ui.layout_columns(
        ui.value_box("Deviance explained (all data)", f"{GLM_DEV_EXPLAINED:.1%}", theme="primary"),
        ui.value_box("2026 test error (MAE)", f"{GLM_TEST_MAE:.2f} pts",
                     ui.p(f"vs. {BASE_TEST_MAE:.2f} pts for a no-model baseline"), theme="success"),
        ui.value_box("Records used", f"{len(reg):,}",
                     ui.p("excludes records with < 20 flights"), theme="secondary"),
        ui.value_box("Overdispersion (scale)", f"{glm.scale:.1f}",
                     ui.p("quasi-binomial standard errors"), theme="light"),
        fill=False,
    ),
    ui.layout_columns(
        ui.card(
            ui.card_header("Predict a delay rate"),
            ui.input_select("reg_airport", "Airport", {a: f"{a}: {AIRPORT_NAMES[a].split(':')[0]}" for a in AIRPORTS},
                            selected="SFO"),
            ui.input_select("reg_carrier", "Airline (airlines that fly there)", CARRIERS),
            ui.input_select("reg_month", "Month", {str(i + 1): m for i, m in enumerate(MONTHS)}, selected="7"),
            ui.input_slider("reg_year", "Year", min=2022, max=2027, value=2026, step=1, sep=""),
            ui.hr(),
            ui.output_ui("reg_prediction"),
        ),
        card("Predicted delay rate across the year for the selected airport and airline",
             ui.output_plot("plot_reg_profile", height="330px"),
             ui.p("Line: model prediction with 95% confidence band. Dots: actual flight-weighted average "
                  "for this airline at this airport in that calendar month (all years).",
                  class_="text-muted small")),
        col_widths=[4, 8],
    ),
    ui.layout_columns(
        card("Adjusted delay rate by month and airport (holding the other predictors constant)",
             ui.output_plot("plot_reg_adjusted", height="400px")),
        col_widths=[12],
    ),
    ui.layout_columns(
        ui.card(
            ui.card_header("Model summary"),
            ui.markdown(f"""
**Model:** binomial generalized linear model (logistic regression on delayed-flight counts),
weighted by arriving flights, with quasi-binomial standard errors (scale = {glm.scale:.1f}).

`{FORMULA}`

**Why this model:** the outcome is a proportion between 0 and 1, so a binomial GLM keeps
predictions between 0% and 100% and its coefficients can be read as **odds ratios**
(an odds ratio above 1 means higher odds of a delay than the reference category).

**Validation:** trained on 2022–2025 and tested on January–July 2026, which the model had not seen.
Flight-weighted MAE = **{GLM_TEST_MAE:.2f} points** vs. **{BASE_TEST_MAE:.2f}** for predicting the
2022–2025 average. The model then refit on all {len(reg):,} records.

**Interpretation:** the odds of a delay in July are about **{np.exp(glm.params['C(month)[T.7]']):.2f}×**
the odds in January, and October's are about **{(1 - np.exp(glm.params['C(month)[T.10]'])):.0%} lower**.
The year trend is {np.exp(glm.params['year']):.3f}× per year. Deviance explained is
{GLM_DEV_EXPLAINED:.1%}. The model describes associations, not causes.
"""),
        ),
        ui.card(
            ui.card_header("Coefficients and odds ratios (filter or sort the table)"),
            ui.output_data_frame("coef_table"),
            full_screen=True,
        ),
        col_widths=[5, 7],
    ),
    ui.accordion(
        ui.accordion_panel("Full statsmodels output (GLM summary)",
                           ui.tags.pre(GLM_SUMMARY_TEXT, style="font-size: 11px; max-height: 500px; overflow: auto;")),
        open=False,
    ),
)

cluster_tab = ui.nav_panel(
    "Clustering (K-means)",
    ui.layout_columns(
        ui.card(
            ui.card_header("Settings"),
            ui.input_slider("k", "Number of clusters (k)", min=2, max=6, value=3, step=1),
            ui.input_checkbox_group("clust_feats", "Features (delays per 100 arriving flights)",
                                    FEATURE_CHOICES, selected=DEFAULT_FEATURES),
            ui.p("Features are standardized before clustering. Part 2 chose k = 3 with four features "
                 "(security excluded) because every cluster had at least 3 airports and the groups were "
                 "the most stable under bootstrap resampling.", class_="text-muted small"),
            ui.hr(),
            ui.output_ui("cluster_metrics"),
        ),
        card("Airports on the first two principal components (colored by cluster)",
             ui.output_plot("plot_pca", height="430px")),
        col_widths=[3, 9],
    ),
    ui.layout_columns(
        card("Silhouette score by k (higher = better separated)",
             ui.output_plot("plot_silhouette", height="300px")),
        card("Cluster profiles: average delays per 100 arriving flights",
             ui.output_plot("plot_cluster_profile", height="300px")),
        col_widths=[4, 8],
    ),
    ui.card(ui.card_header("Cluster membership"), ui.output_data_frame("cluster_table")),
)

forecast_tab = ui.nav_panel(
    "Forecasting",
    ui.layout_columns(
        ui.card(
            ui.card_header("Settings"),
            ui.input_select("fc_scope", "Series", {"ALL": "All 20 airports combined",
                                                   **{a: a for a in AIRPORTS}}),
            ui.input_radio_buttons("fc_model", "Model", FC_MODELS, selected="sarima"),
            ui.input_slider("fc_h", "Forecast horizon (months after July 2026)", min=3, max=18, value=12),
            ui.hr(),
            ui.output_ui("fc_metrics"),
        ),
        card("Actual monthly delay rate, 2026 back-test, and forecast",
             ui.output_plot("plot_forecast", height="460px"),
             ui.p("Back-test: the model is trained on Jan 2022–Dec 2025 and predicts Jan–Jul 2026 "
                  "(dashed). Forecast: refit on all 55 months. Shaded bands (SARIMA only) are 80% and "
                  "95% prediction intervals.", class_="text-muted small")),
        col_widths=[3, 9],
    ),
    ui.card(ui.card_header("Forecast values"), ui.output_data_frame("fc_table")),
)

models_panel = ui.nav_panel(
    "Models",
    ui.navset_card_underline(regression_tab, cluster_tab, forecast_tab, id="model_tabs"),
)

sidebar = ui.sidebar(
    ui.panel_conditional(
        "input.main_tabs !== 'Models'",
        ui.h6("Filters"),
        ui.input_selectize("f_airports", "Airports", {a: a for a in AIRPORTS}, selected=AIRPORTS,
                           multiple=True, options={"plugins": ["remove_button"]}),
        ui.div(ui.input_action_link("all_airports", "Select all"), " · ",
               ui.input_action_link("no_airports", "Clear"), class_="small mb-2"),
        ui.input_selectize("f_carriers", "Airlines (empty = all)", CARRIERS, selected=[],
                           multiple=True, options={"plugins": ["remove_button"]}),
        ui.input_slider("f_dates", "Date range", min=DATE_MIN, max=DATE_MAX,
                        value=(DATE_MIN, DATE_MAX), time_format="%b %Y"),
        ui.input_radio_buttons("f_metric", "Measure shown in charts",
                               {"rate": "Delay rate (%)", "minutes": "Minutes per delayed flight"}),
        ui.input_checkbox("f_lowsample", "Exclude low-sample records (< 20 flights)", value=True),
        ui.output_ui("filter_status"),
    ),
    ui.panel_conditional(
        "input.main_tabs === 'Models'",
        ui.markdown("**Models tab**\n\nEach model has its own controls. The models use the full "
                    "cleaned dataset, so the sidebar filters do not apply here."),
    ),
    width=290,
)

app_ui = ui.page_navbar(
    overview_panel, viz_panel, tables_panel, models_panel,
    title="U.S. Airline Delay Explorer (2022–2026)",
    id="main_tabs",
    sidebar=sidebar,
    fillable=False,
    footer=ui.div("Mahri Mammetmyradova · Data: U.S. Bureau of Transportation Statistics (BTS), "
                  "20 major U.S. airports, Jan 2022 – Jul 2026",
                  class_="text-muted small text-center py-2"),
    window_title="Airline Delay Explorer",
)


# --------------------------------------------------------------------------------------
# 6. Server
# --------------------------------------------------------------------------------------
def server(input, output, session):

    # ---------- filters ----------
    @reactive.effect
    @reactive.event(input.all_airports)
    def _():
        ui.update_selectize("f_airports", selected=AIRPORTS)

    @reactive.effect
    @reactive.event(input.no_airports)
    def _():
        ui.update_selectize("f_airports", selected=[])

    @reactive.calc
    def fdf():
        d = df
        airports = input.f_airports() or AIRPORTS
        d = d[d.airport.isin(airports)]
        if input.f_carriers():
            d = d[d.carrier_name.isin(input.f_carriers())]
        start, end = input.f_dates()
        d = d[(d.date >= pd.Timestamp(start).replace(day=1)) & (d.date <= pd.Timestamp(end))]
        if input.f_lowsample():
            d = d[d.low_sample_flag == 0]
        return d

    def need_data():
        d = fdf()
        if d.empty or d.arr_flights.sum() == 0:
            raise ValueError("No records match the current filters. Widen the filters in the sidebar.")
        return d

    @render.ui
    def filter_status():
        d = fdf()
        note = "" if input.f_airports() else " (no airports chosen, so all are shown)"
        return ui.p(f"{len(d):,} of {len(df):,} records selected{note}.", class_="text-muted small")

    # ---------- overview KPIs ----------
    @render.text
    def kpi_records():
        return f"{len(fdf()):,}"

    @render.text
    def kpi_flights():
        return f"{int(fdf().arr_flights.sum()):,}"

    @render.text
    def kpi_rate():
        d = fdf()
        return "–" if d.arr_flights.sum() == 0 else f"{d.arr_del15.sum() / d.arr_flights.sum() * 100:.1f}%"

    @render.text
    def kpi_minutes():
        d = fdf()
        return "–" if d.arr_del15.sum() == 0 else f"{d.arr_delay.sum() / d.arr_del15.sum():.0f} min"

    # ---------- visualizations ----------
    @render.plot
    def plot_trend():
        d, m = need_data(), input.f_metric()
        fig, ax = plt.subplots(figsize=(8, 3.6))
        chosen = input.f_airports()
        if chosen and len(chosen) <= 5:
            s = metric_by(d, ["date", "airport"], m).unstack()
            for i, a in enumerate(s.columns):
                ax.plot(s.index, s[a], lw=1.8, label=a, color=CLUSTER_COLORS[i % 6])
            ax.legend(ncol=5, fontsize=8, loc="upper left")
        else:
            s = metric_by(d, "date", m)
            ax.plot(s.index, s.values, color=BLUE, lw=2, label="Selected airports combined")
            ax.fill_between(s.index, s.values, s.min() * 0.9, color=BLUE, alpha=0.08)
            ax.legend(fontsize=8, loc="upper left")
            ax.set_title("Pick 5 or fewer airports to see one line each", fontsize=9,
                         fontweight="normal", color="#666")
        for y in range(d.year.min(), d.year.max() + 1):
            ax.axvspan(pd.Timestamp(f"{y}-06-01"), pd.Timestamp(f"{y}-08-31"), color=RED, alpha=0.05)
        ax.set_ylabel(metric_label(m))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        fig.tight_layout()
        return fig

    @render.plot
    def plot_season():
        d, m = need_data(), input.f_metric()
        s = metric_by(d, "month", m).reindex(range(1, 13))
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        colors = [RED if mo in (6, 7, 8) else (GREEN if mo in (9, 10, 11) else GRAY) for mo in range(1, 13)]
        ax.bar(MONTHS, s.values, color=colors)
        for i, v in enumerate(s.values):
            if pd.notna(v):
                ax.text(i, v, f"{v:.1f}" if m == "rate" else f"{v:.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(metric_label(m))
        ax.set_ylim(0, np.nanmax(s.values) * 1.15)
        ax.set_title("Summer in red, fall in green", fontsize=9, fontweight="normal", color="#666")
        fig.tight_layout()
        return fig

    @render.plot
    def plot_airports():
        d, m = need_data(), input.f_metric()
        s = metric_by(d, "airport", m).sort_values()
        overall = metric_by(d.assign(all=1), "all", m).iloc[0]
        fig, ax = plt.subplots(figsize=(5, 4.6))
        ax.barh(s.index, s.values, color=[ORANGE if v >= overall else BLUE for v in s.values])
        ax.axvline(overall, color="black", ls="--", lw=1)
        ax.text(overall, len(s) - 0.4, " overall", fontsize=8)
        for i, v in enumerate(s.values):
            ax.text(v, i, f" {v:.1f}" if m == "rate" else f" {v:.0f}", va="center", fontsize=8)
        ax.set_xlabel(metric_label(m))
        ax.set_xlim(0, s.max() * 1.15)
        ax.grid(axis="y", alpha=0)
        fig.tight_layout()
        return fig

    @render.plot
    def plot_causes():
        d = need_data()
        g = d.groupby("airport")[list(CAUSES_CT) + ["arr_flights"]].sum()
        per100 = (g[list(CAUSES_CT)].div(g.arr_flights, axis=0) * 100).rename(columns=CAUSES_CT)
        per100 = per100.loc[per100.sum(axis=1).sort_values().index]
        fig, ax = plt.subplots(figsize=(7, 4.6))
        left = np.zeros(len(per100))
        for c in per100.columns:
            ax.barh(per100.index, per100[c], left=left, color=CAUSE_COLORS[c], label=c)
            left += per100[c].values
        ax.set_xlabel("Delays per 100 arriving flights (by reported cause)")
        ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        ax.grid(axis="y", alpha=0)
        fig.tight_layout()
        return fig

    @render.plot
    def plot_carriers():
        d, m = need_data(), input.f_metric()
        top = d.groupby("carrier_name").arr_flights.sum().nlargest(12).index
        s = metric_by(d[d.carrier_name.isin(top)], "carrier_name", m).sort_values()
        overall = metric_by(d.assign(all=1), "all", m).iloc[0]
        fig, ax = plt.subplots(figsize=(5, 4.2))
        labels = [n.replace(" Network", "").replace(" Inc.", "")[:26] for n in s.index]
        ax.barh(labels, s.values, color=[ORANGE if v >= overall else BLUE for v in s.values])
        ax.axvline(overall, color="black", ls="--", lw=1)
        for i, v in enumerate(s.values):
            ax.text(v, i, f" {v:.1f}" if m == "rate" else f" {v:.0f}", va="center", fontsize=8)
        ax.set_xlabel(metric_label(m))
        ax.set_xlim(0, s.max() * 1.18)
        ax.grid(axis="y", alpha=0)
        fig.tight_layout()
        return fig

    @render.plot
    def plot_heatmap():
        d, m = need_data(), input.f_metric()
        h = metric_by(d, ["airport", "month"], m).unstack().reindex(columns=range(1, 13))
        h = h.loc[h.mean(axis=1).sort_values(ascending=False).index]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        im = ax.imshow(h.values, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(12), MONTHS)
        ax.set_yticks(range(len(h)), h.index, fontsize=8)
        ax.grid(False)
        if len(h) <= 20:
            for i in range(h.shape[0]):
                for j in range(12):
                    v = h.values[i, j]
                    if pd.notna(v):
                        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                                color="white" if v > np.nanpercentile(h.values, 75) else "black")
        fig.colorbar(im, ax=ax, label=metric_label(m), fraction=0.04)
        fig.tight_layout()
        return fig

    # ---------- tables ----------
    @render.data_frame
    def summary_table():
        d = need_data()
        key = input.group_by()
        g = d.groupby(key)[["arr_flights", "arr_del15", "arr_delay", "arr_cancelled"] + list(CAUSES_CT)].sum()
        out = pd.DataFrame({
            "Arriving flights": g.arr_flights.astype(int),
            "Delayed flights": g.arr_del15.astype(int),
            "Delay rate (%)": (g.arr_del15 / g.arr_flights * 100).round(1),
            "Min per delayed flight": (g.arr_delay / g.arr_del15.replace(0, np.nan)).round(1),
            "Cancelled (%)": (g.arr_cancelled / g.arr_flights * 100).round(2),
        })
        for c, lab in CAUSES_CT.items():
            out[f"{lab} /100"] = (g[c] / g.arr_flights * 100).round(2)
        out = out.reset_index()
        if key == "month":
            out = out.sort_values("month")
            out["month"] = out.month.map(lambda i: MONTHS[i - 1])
        elif key == "season":
            out["season"] = pd.Categorical(out.season, ["Winter", "Spring", "Summer", "Fall"])
            out = out.sort_values("season")
            out["season"] = out.season.astype(str)
        elif key in ("airport", "carrier_name"):
            out = out.sort_values("Delay rate (%)", ascending=False)
        out = out.rename(columns={"airport": "Airport", "carrier_name": "Airline", "year": "Year",
                                  "month": "Month", "season": "Season"})
        return render.DataGrid(out, width="100%", height="360px")

    SNAPSHOT_COLS = {"year_month": "Month", "airport": "Airport", "carrier_name": "Airline",
                     "arr_flights": "Arriving flights", "arr_del15": "Delayed (15+ min)",
                     "delay_rate": "Delay rate (%)", "minutes_per_delayed_flight": "Min per delayed flight",
                     "carrier_ct": "Carrier delays", "weather_ct": "Weather delays", "nas_ct": "NAS delays",
                     "security_ct": "Security delays", "late_aircraft_ct": "Late-aircraft delays",
                     "arr_cancelled": "Cancelled", "low_sample_flag": "Low sample"}

    @reactive.calc
    def snapshot():
        d = fdf().sort_values(["date", "airport", "carrier_name"], ascending=[False, True, True])
        s = d[list(SNAPSHOT_COLS)].rename(columns=SNAPSHOT_COLS).copy()
        s["Delay rate (%)"] = (s["Delay rate (%)"] * 100).round(1)
        s["Min per delayed flight"] = s["Min per delayed flight"].round(1)
        for c in ["Carrier delays", "Weather delays", "NAS delays", "Security delays", "Late-aircraft delays"]:
            s[c] = s[c].round(1)
        return s

    @render.data_frame
    def data_table():
        return render.DataGrid(snapshot(), filters=True, width="100%", height="520px")

    @render.download(filename="airline_delays_filtered.csv")
    def download_csv():
        yield snapshot().to_csv(index=False)

    # ---------- Model 1: regression ----------
    @reactive.effect
    def _update_carriers():
        a = input.reg_airport()
        options = (reg[reg.airport == a].groupby("carrier_name").arr_flights.sum()
                   .sort_values(ascending=False).index.tolist())
        current = input.reg_carrier()
        ui.update_select("reg_carrier", choices=options,
                         selected=current if current in options else options[0])

    @reactive.calc
    def reg_profile():
        a, c, y = input.reg_airport(), input.reg_carrier(), input.reg_year()
        if c not in set(reg.carrier_name):
            return None
        new = pd.DataFrame({"airport": a, "carrier_name": c, "month": range(1, 13), "year": y})
        pf = glm.get_prediction(new).summary_frame(alpha=0.05)
        pf.index = range(1, 13)
        return pf * 100

    @render.ui
    def reg_prediction():
        pf = reg_profile()
        if pf is None:
            return ui.p("Choose an airline.")
        mo = int(input.reg_month())
        r = pf.loc[mo]
        hist = reg[(reg.airport == input.reg_airport()) & (reg.carrier_name == input.reg_carrier())
                   & (reg.month == mo)]
        actual = (f"Actual average for this airline, airport and month (all years): "
                  f"<b>{hist.arr_del15.sum() / hist.arr_flights.sum() * 100:.1f}%</b> "
                  f"from {int(hist.arr_flights.sum()):,} flights."
                  if len(hist) else "No actual records for this combination in that month.")
        return ui.div(
            ui.h6("Predicted delay rate"),
            ui.h2(f"{r['mean']:.1f}%", style=f"color:{BLUE}; margin:0"),
            ui.p(f"95% CI {r['mean_ci_lower']:.1f}% – {r['mean_ci_upper']:.1f}%", class_="text-muted"),
            ui.p(f"{input.reg_carrier()} at {input.reg_airport()}, {MONTHS[mo - 1]} {input.reg_year()}."),
            ui.p(ui.HTML(actual), class_="small"),
            ui.p("2027 is an extrapolation of the yearly trend.", class_="small text-muted")
            if input.reg_year() == 2027 else None,
        )

    @render.plot
    def plot_reg_profile():
        pf = reg_profile()
        if pf is None:
            return None
        a, c = input.reg_airport(), input.reg_carrier()
        fig, ax = plt.subplots(figsize=(8, 3.4))
        x = np.arange(12)
        ax.fill_between(x, pf.mean_ci_lower, pf.mean_ci_upper, color=BLUE, alpha=0.18, label="95% CI")
        ax.plot(x, pf["mean"], "-o", color=BLUE, ms=4, label=f"GLM prediction ({input.reg_year()})")
        hist = reg[(reg.airport == a) & (reg.carrier_name == c)]
        if len(hist):
            act = metric_by(hist, "month", "rate").reindex(range(1, 13))
            ax.plot(x, act.values, "o", color="black", ms=5, label="Actual (all years)")
        mo = int(input.reg_month()) - 1
        ax.axvline(mo, color=ORANGE, lw=1.5, ls=":")
        ax.set_xticks(x, MONTHS)
        ax.set_ylabel("Delayed flights (%)")
        ax.legend(fontsize=8, loc="upper right", ncol=3)
        fig.tight_layout()
        return fig

    @render.plot
    def plot_reg_adjusted():
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
        colors = [RED if mo in (6, 7) else (BLUE if mo in (9, 10, 11) else GRAY) for mo in range(1, 13)]
        axes[0].bar(MONTHS, ADJ_MONTH.values, color=colors)
        axes[0].axhline(OVERALL_RATE, color="black", ls="--", lw=1, label="Overall average")
        for i, v in enumerate(ADJ_MONTH.values):
            axes[0].text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
        axes[0].set_title("Adjusted delay rate by month")
        axes[0].set_ylabel("Delayed flights (%)")
        axes[0].set_ylim(0, ADJ_MONTH.max() + 3)
        axes[0].legend(loc="upper left", fontsize=8)
        sel = input.reg_airport()
        axes[1].barh(ADJ_AIRPORT.index, ADJ_AIRPORT.values,
                     color=[ORANGE if a == sel else BLUE for a in ADJ_AIRPORT.index])
        axes[1].axvline(OVERALL_RATE, color="black", ls="--", lw=1)
        for i, v in enumerate(ADJ_AIRPORT.values):
            axes[1].text(v + 0.2, i, f"{v:.1f}", va="center", fontsize=7.5)
        axes[1].set_title(f"Adjusted delay rate by airport ({sel} highlighted)")
        axes[1].set_xlabel("Delayed flights (%)")
        axes[1].set_xlim(0, ADJ_AIRPORT.max() + 3)
        axes[1].tick_params(axis="y", labelsize=8)
        axes[1].grid(axis="y", alpha=0)
        fig.tight_layout()
        return fig

    @render.data_frame
    def coef_table():
        return render.DataGrid(COEF_TABLE, filters=True, width="100%", height="380px")

    # ---------- Model 2: clustering ----------
    @reactive.calc
    def clustering():
        feats = list(input.clust_feats())
        if len(feats) < 2:
            return None
        F = CLUSTER_FEATS[feats]
        X = StandardScaler().fit_transform(F)
        k = input.k()
        km = KMeans(k, random_state=42, n_init=50).fit(X)
        lab = pd.Series(km.labels_, index=F.index)
        order = AIRPORT_DELAY.groupby(lab).mean().sort_values(ascending=False).index
        relabel = {old: new for new, old in enumerate(order, start=1)}
        lab = lab.map(relabel)
        sil = {kk: silhouette_score(X, KMeans(kk, random_state=42, n_init=50).fit_predict(X))
               for kk in range(2, 7)}
        pca = PCA(n_components=2).fit(X)
        return dict(F=F, X=X, lab=lab, sil=sil, pca=pca, pcs=pca.transform(X), feats=feats, k=k)

    def need_clusters():
        c = clustering()
        if c is None:
            raise ValueError("Choose at least two features.")
        return c

    @render.ui
    def cluster_metrics():
        c = clustering()
        if c is None:
            return ui.p("Choose at least two features.", class_="text-danger")
        sizes = c["lab"].value_counts()
        ev = c["pca"].explained_variance_ratio_
        return ui.div(
            ui.p(ui.HTML(f"Silhouette score: <b>{c['sil'][c['k']]:.2f}</b>")),
            ui.p(ui.HTML(f"Smallest cluster: <b>{sizes.min()}</b> airports")),
            ui.p(ui.HTML(f"PC1 + PC2 explain <b>{ev.sum():.0%}</b> of the variation")),
            ui.p("Silhouette scores near 0.25–0.35 mean the groups overlap, so read them as tendencies.",
                 class_="small text-muted"),
        )

    @render.plot
    def plot_pca():
        c = need_clusters()
        pcs, lab, pca = c["pcs"], c["lab"], c["pca"]
        fig, ax = plt.subplots(figsize=(9, 4.6))
        for cl in sorted(lab.unique()):
            idx = (lab == cl).values
            ax.scatter(pcs[idx, 0], pcs[idx, 1], s=110, color=CLUSTER_COLORS[cl - 1], edgecolor="white",
                       label=f"Cluster {cl}", zorder=3)
        for i, ap in enumerate(lab.index):
            ax.annotate(ap, (pcs[i, 0], pcs[i, 1]), xytext=(5, 4), textcoords="offset points", fontsize=8)
        scale = np.abs(pcs).max() * 0.8
        for j, var in enumerate(c["feats"]):
            vx, vy = pca.components_[0, j] * scale, pca.components_[1, j] * scale
            ax.annotate("", xy=(vx, vy), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.3))
            ax.text(vx * 1.1, vy * 1.1, var, color="#444", fontsize=9, ha="center", fontweight="bold")
        ev = pca.explained_variance_ratio_
        ax.set_xlabel(f"PC1 ({ev[0]:.0%} of variation)")
        ax.set_ylabel(f"PC2 ({ev[1]:.0%} of variation)")
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        return fig

    @render.plot
    def plot_silhouette():
        c = need_clusters()
        ks, vals = list(c["sil"]), list(c["sil"].values())
        fig, ax = plt.subplots(figsize=(4.5, 3))
        ax.bar([str(k) for k in ks], vals, color=[ORANGE if k == c["k"] else BLUE for k in ks])
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xlabel("k")
        ax.set_ylabel("Silhouette")
        ax.set_ylim(0, max(vals) * 1.2)
        fig.tight_layout()
        return fig

    @render.plot
    def plot_cluster_profile():
        c = need_clusters()
        prof = c["F"].groupby(c["lab"]).mean()
        prof["All delays (%)"] = AIRPORT_DELAY.groupby(c["lab"]).mean()
        z = (prof - prof.mean()) / prof.std().replace(0, 1)
        fig, ax = plt.subplots(figsize=(8, 3))
        im = ax.imshow(z.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
        ax.set_xticks(range(prof.shape[1]), prof.columns)
        ax.set_yticks(range(len(prof)), [f"Cluster {i} (n={int((c['lab'] == i).sum())})" for i in prof.index])
        ax.grid(False)
        for i in range(prof.shape[0]):
            for j in range(prof.shape[1]):
                ax.text(j, i, f"{prof.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
        fig.colorbar(im, ax=ax, label="Relative to other clusters (z)", fraction=0.03)
        fig.tight_layout()
        return fig

    @render.data_frame
    def cluster_table():
        c = need_clusters()
        t = c["F"].round(2).assign(**{"All delays (%)": AIRPORT_DELAY.round(1)})
        t.insert(0, "Cluster", c["lab"])
        t.insert(1, "Airport name", [AIRPORT_NAMES[a] for a in t.index])
        t = t.reset_index().rename(columns={"airport": "Airport"}).sort_values(["Cluster", "Airport"])
        return render.DataGrid(t, width="100%", height="320px")

    # ---------- Model 3: forecasting ----------
    @reactive.calc
    def forecast():
        series = monthly_series(input.fc_scope())
        model, h = input.fc_model(), input.fc_h()
        train_s = series[:"2025-12-01"]
        test_s = series["2026-01-01":]
        bt, _, _ = run_forecast(train_s, model, len(test_s))
        naive_bt, _, _ = run_forecast(train_s, "naive", len(test_s))
        fc, ci80, ci95 = run_forecast(series, model, h)
        return dict(series=series, test=test_s, bt=bt, fc=fc, ci80=ci80, ci95=ci95,
                    mae=np.mean(np.abs(test_s.values - bt.values)),
                    bias=np.mean(bt.values - test_s.values),
                    naive_mae=np.mean(np.abs(test_s.values - naive_bt.values)))

    @render.ui
    def fc_metrics():
        f = forecast()
        better = f["mae"] < f["naive_mae"]
        return ui.div(
            ui.h6("Back-test, Jan–Jul 2026"),
            ui.p(ui.HTML(f"Mean absolute error: <b>{f['mae']:.2f} pts</b>")),
            ui.p(ui.HTML(f"Average bias: <b>{f['bias']:+.2f} pts</b> "
                         f"({'over' if f['bias'] > 0 else 'under'}-predicts)")),
            ui.p(ui.HTML(f"Seasonal naive baseline: {f['naive_mae']:.2f} pts. This model is "
                         f"<b style='color:{GREEN if better else RED}'>{'better' if better else 'worse'}</b>.")),
        )

    @render.plot
    def plot_forecast():
        f = forecast()
        s = f["series"]
        fig, ax = plt.subplots(figsize=(10, 4.6))
        ax.plot(s.index, s.values, color="black", lw=1.5, label="Actual monthly delay rate")
        ax.plot(f["bt"].index, f["bt"].values, "s--", color=ORANGE, ms=4, label="Back-test prediction (Jan–Jul 2026)")
        if f["ci95"] is not None:
            ax.fill_between(f["fc"].index, f["ci95"].iloc[:, 0], f["ci95"].iloc[:, 1], color=BLUE, alpha=0.12,
                            label="95% interval")
            ax.fill_between(f["fc"].index, f["ci80"].iloc[:, 0], f["ci80"].iloc[:, 1], color=BLUE, alpha=0.25,
                            label="80% interval")
        ax.plot(f["fc"].index, f["fc"].values, "o-", color=BLUE, ms=4, label="Forecast")
        ax.axvline(s.index[-1], color=GRAY, ls=":")
        ax.axvspan(pd.Timestamp("2026-01-01"), s.index[-1], color=ORANGE, alpha=0.06)
        scope = "all 20 airports" if input.fc_scope() == "ALL" else input.fc_scope()
        ax.set_title(f"{FC_MODELS[input.fc_model()]}: {scope}", fontsize=11)
        ax.set_ylabel("Delayed flights (%)")
        ax.legend(fontsize=8, loc="upper left", ncol=3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        fig.tight_layout()
        return fig

    @render.data_frame
    def fc_table():
        f = forecast()
        t = pd.DataFrame({"Month": f["fc"].index.strftime("%b %Y"), "Forecast (%)": f["fc"].values.round(1)})
        if f["ci95"] is not None:
            t["80% low"] = f["ci80"].iloc[:, 0].values.round(1)
            t["80% high"] = f["ci80"].iloc[:, 1].values.round(1)
            t["95% low"] = f["ci95"].iloc[:, 0].values.round(1)
            t["95% high"] = f["ci95"].iloc[:, 1].values.round(1)
        return render.DataGrid(t, width="100%", height="300px")


app = App(app_ui, server)
