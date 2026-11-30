# Real-Time Inflation Tracker

I built a Python pipeline to nowcast monthly year-on-year inflation across **15 G20 economies**. It combines weekly Google Trends and financial-market signals to estimate inflation ahead of the official monthly release and update that estimate as more data arrive. In the thesis backtest, the pooled LSTM reduced average country RMSE by **9.2% versus pooled AR(1)** and beat both the random walk and pooled AR(1) in **9 of 15 economies**.

The project comes from my Economics MSc thesis at FAU Erlangen-Nürnberg. [Read the thesis (PDF)](masters-thesis.pdf)

## Pipeline

1. **Collect the inputs.** I scraped Google Trends Explore using Python and PyAutoGUI on Windows to automate the browser’s CSV exports. I downloaded weekly data in overlapping windows and a separate long-span monthly series for normalization, then checked that each CSV covered its expected dates. The other inputs are market series and official monthly consumer-price inflation. [Data sources](docs/preprocessing.md#data-sources)
2. **Preprocess the series.** Stitch overlapping search histories, adjust breaks, smooth and detrend the series, and transform search and market variables. [Data preprocessing](docs/preprocessing.md)
3. **Build mixed-frequency panels.** Align weekly predictor values with each country-month and construct the information available at each weekly checkpoint. [MIDAS and weekly tracking](docs/midas.md)
4. **Define the LSTM.** Combine a sequence of search and market features with country indicators and lagged inflation. [Model code](analysis/prog/model/B_umidas/B_LSTM.py)
5. **Tune with Optuna.** Select hyperparameters on three pre-2020 validation folds.
6. **Evaluate the nowcasts.** Refit the pooled model month by month in an expanding-window backtest. [Backtest design](docs/hyperparameter-optimization.md#expanding-window-backtest)

## LSTM model

Two LSTM layers encode a sequence of country-month observations built from search and market features. The final hidden state is combined with the previous month's inflation and country indicators. A fully connected layer with ReLU and dropout then produces one estimate of current-month year-on-year inflation.

<p align="center">
  <img src="docs/figures/lstm-cell.png" alt="Illustrative LSTM cell showing how the forget, input, and output gates control the cell and hidden states." width="50%">
</p>

*Thesis Figure 5 illustrates the gates inside one LSTM cell. The thesis credits Nair et al. (2025).*

The main model uses a pooled U-MIDAS panel with all four weekly feature slots. For weekly updates, I tested one LSTM trained across all four week positions and four LSTMs trained separately for their respective weeks. The shared model also receives the week position as an input. [Shared weekly model](analysis/prog/model/C_onemodel/C_onemodel_LSTM.py) · [Week-specific models](analysis/prog/model/D_weekspecific/D_weekspecific_LSTM.py)

## Optuna tuning and expanding window scheme

I used 150 Optuna trials per archived LSTM study to search over sequence length, layer count and width, dropout, and training settings. Each trial used three expanding validation folds covering 2017, 2018, and 2019. The objective averaged country-level RMSE within each fold, then averaged the fold scores. The final backtest started in January 2020. [Search space and selected settings](docs/hyperparameter-optimization.md)

<p align="center">
  <img src="docs/figures/expanding-window-and-optuna.png" alt="The thesis timeline shows monthly expanding-window refits and three separate pre-2020 Optuna validation folds." width="50%">
</p>

*Thesis Figure 7 shows the two-stage evaluation design. Its 2025-10 label differs from the September 2025 sample endpoint stated in the thesis text.*

## Results

### Monthly nowcasts

In the thesis backtest, the pooled LSTM achieved the lowest average country RMSE, **0.8006**, an **8.16% reduction versus the random walk** and a **9.20% reduction versus pooled AR(1)**. It beat both benchmarks in 9 of 15 economies. It beat AR(1) in 10 economies during the 2021–2023 inflation surge and in 3 during the subsequent normalization period. [Country and period results in the thesis](masters-thesis.pdf#page=43)

| Model | Mean country RMSE | Change vs. random walk | Change vs. pooled AR(1) |
|---|---:|---:|---:|
| Random walk | 0.8717 | 0.00% | −1.13% |
| Pooled AR(1) | 0.8817 | +1.14% | 0.00% |
| LASSO | 0.8597 | −1.38% | −2.50% |
| XGBoost | 1.4792 | +69.69% | +67.77% |
| **Pooled LSTM** | **0.8006** | **−8.16%** | **−9.20%** |

<p align="center">
  <img src="docs/figures/monthly-inflation-nowcasts.png" alt="Actual and LSTM-estimated year-on-year inflation from 2020 to 2025 for the United States, Germany, France, and South Korea." width="50%">
</p>

*The black line is observed monthly inflation. The colored line is the LSTM estimate. Selected economies from thesis Figure 8.*

### Weekly updates

The shared LSTM had lower average RMSE at every weekly checkpoint than the corresponding week-specific LSTM. Its RMSE fell from **0.7857 in week one to 0.7768 in week four**, a **1.13% reduction**. [Weekly RMSE by checkpoint](docs/midas.md#weekly-results)

<p align="center">
  <img src="docs/figures/weekly-inflation-nowcasts.png" alt="Four weekly nowcasts per month for eight economies, plotted against an interpolated monthly inflation series." width="75%">
</p>

*The colored points show weeks one through four. The black line interpolates the official monthly series for display. Thesis Figure 11.*

### What the LSTM used

The SHAP summary highlights oil, Finance searches, and exchange rates among the most influential inputs after excluding lagged inflation. These are attributions to the fitted model's predictions.

<p align="center">
  <img src="docs/figures/lstm-shap-summary.png" alt="SHAP summary for the U-MIDAS LSTM, ranked by feature importance, with oil, Finance searches, and the exchange rate at the top." width="50%">
</p>

*In thesis Figure 9, asterisks identify market variables. The other rows are Google Trends features.*

## License

Copyright © 2026 Yigit Coskun. All rights reserved. [License](LICENSE)
