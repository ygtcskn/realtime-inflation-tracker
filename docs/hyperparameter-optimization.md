# Pooled LSTM tuning with Optuna

I tuned the pooled U-MIDAS LSTM to estimate monthly year-on-year inflation across 15 G20 economies. The model processes sequences of Google Trends and financial features, then combines the final LSTM state with lagged inflation and country indicators. The Optuna archive calls this variant `B_ARX_LSTM`. [Model code](../analysis/prog/model/B_umidas/B_LSTM.py) · [MIDAS design](midas.md)

## Expanding validation folds

I ran 150 trials using Optuna's Tree-structured Parzen Estimator with seed 42. Each trial used three expanding validation folds before the January 2020 backtest.

<p align="center">
  <img src="figures/optuna-validation-folds.png" alt="Three expanding training windows beginning in 2005, with separate validation folds in 2017, 2018, and 2019." width="80%">
</p>

| Fold | Training data | Validation data |
|---|---|---|
| 1 | January 2005–December 2016 | 2017 |
| 2 | January 2005–December 2017 | 2018 |
| 3 | January 2005–December 2018 | 2019 |

For each fold, I fit the feature and target scalers on the training data and trained for up to 75 epochs, with early stopping after 10 epochs without improvement in validation loss. I calculated validation RMSE separately for each country, averaged those scores with equal country weights, then averaged the three fold scores. Optuna minimized that final average.

## Search space and selected settings

The best archived trial scored **0.419510 mean validation RMSE**. The pooled forecast script uses the eight selected settings below. The tuning scripts and study files are in the private thesis archive. [Pooled LSTM configuration](../analysis/prog/model/B_umidas/B_LSTM.py#L29)

| Hyperparameter | Search space | Selected |
|---|---|---:|
| LSTM hidden size | 32, 64, or 128 | 128 |
| Sequence length | 6–24 months | 23 months |
| LSTM layers | 1 or 2 | 2 |
| Fully connected layer width | 32, 64, or 128 | 128 |
| Dropout | 0.0–0.5 | 0.061183 |
| Learning rate | 0.0001–0.003, log scale | 0.00109129 |
| Batch size | 16, 32, or 64 | 16 |
| Weight decay | 0.00001–0.01, log scale | 0.000396788 |

## Expanding-window backtest

After selecting the settings, I held them fixed and refit the model each month. The backtest begins in January 2020 and uses a sample running through September 2025. The thesis reports a **0.8006 mean country RMSE** for this backtest. The earlier 0.419510 score was used for model selection. [Main results](../README.md#results) · [Thesis evaluation design](../masters-thesis.pdf#page=36)

<p align="center">
  <img src="figures/expanding-window-backtest.png" alt="Monthly backtest starting in January 2020, with the training window growing by one month at each forecast date." width="80%">
</p>

*The original diagram labels its endpoint October 2025. The thesis text gives September 2025 as the sample endpoint.*

The thesis uses a historical simulation. Some [archived preprocessing steps](preprocessing.md#google-trends) can use observations after a forecast date, and the archived LSTM sequence builder omits the last eligible sequence.

## Other models

I also tested a monthly-only LSTM and versions that fed lagged inflation into the recurrent layers. The [shared weekly LSTM](midas.md#one-model-fits-all-and-week-specific) was tuned separately on week-four RMSE, while the Week-Specific models reused the pooled U-MIDAS settings.

I also tuned the XGBoost benchmark with Optuna using the same expanding validation folds.
