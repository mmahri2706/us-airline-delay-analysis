# Model Building Part 2

**Student:** Mahri Mammetmyradova

This folder contains the Model Building Part 2 report for the U.S. airline delay project (20 major U.S. airports, January 2022 – July 2026).

| File | Description |
|---|---|
| `Mammetmyradova_Model_Building_Part2.ipynb` | Jupyter notebook: the full written report with all analysis code (code cells are hidden/collapsed) |
| `Mammetmyradova_Model_Building_Part2.pdf` | PDF version of the report (no code) |
| `Mammetmyradova_Model_Building_Part2.docx` | Word version of the report (no code) |

## Methods

1. **Regression:** binomial GLM of flight delay rates (with a gradient-boosting comparison), tested on held-out 2026 data
2. **Clustering:** K-means on delays per 100 flights, with PCA, bootstrap stability, and Ward agreement checks
3. **Forecasting:** Holt-Winters, SARIMA, and seasonal baselines compared with rolling-origin evaluation, plus a 12-month forecast

## How to run

The notebook reads `BTS_top20_airline.xlsx` from this folder or from the repository root (in Google Colab it asks for an upload). Required packages: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `statsmodels`, `scipy`, `openpyxl`. Run all cells from top to bottom (about one minute).
