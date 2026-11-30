# MIDAS and weekly tracking

I use mixed data sampling (MIDAS) to estimate monthly year-on-year CPI inflation from weekly Google Trends and market data. Each country-month has one inflation target. In unrestricted MIDAS (U-MIDAS), I put each predictor's four weekly observations in separate columns so the model can learn how much each week contributes.

## From weekly observations to one monthly row

Panel A of thesis Table 2 shows the original alignment. The monthly target exists once, while the predictor is observed four times. Panel B reshapes those four observations into Week 1 through Week 4 columns on the same row as the target. The panel builder applies this layout to 236 search series and seven financial features. It also adds the previous month's inflation and country indicators. [Thesis Table 2](../masters-thesis.pdf#page=25) · [Panel construction code](../analysis/prog/prep/gt/6_panel.py)

<p align="center">
  <img src="figures/thesis-midas-alignment.png" alt="Thesis Table 2 showing four weekly predictor observations aligned with one monthly target, then reshaped into four weekly columns per monthly row." width="50%">
</p>

## Real example from the dataset

The U.S. row for **June 2022** in the archived U-MIDAS panel has a June inflation target of **9.060%** and a May inflation lag of **8.582%**. The example below shows the four columns for the oil predictor. These are 52-week changes in log oil prices, rounded to three decimals.

| Country-month | June inflation (YoY) | Week 1 · Jun 3 | Week 2 · Jun 10 | Week 3 · Jun 17 | Week 4 · Jun 24 |
|---|---:|---:|---:|---:|---:|
| United States · June 2022 | 9.060% | 0.535 | 0.532 | 0.425 | 0.374 |

Both weekly designs estimate that same June inflation rate. The target is the value used later to score each nowcast. The oil values available to the model depend on the checkpoint.

## One-Model-Fits-All and Week-Specific

**One-Model-Fits-All** trains a single LSTM across all four checkpoints and all countries. Each country-month has four versions in the training panel. Each version keeps the same input shape by filling future slots with the most recent available observation. The model also receives `week_position` as a separate input so it can distinguish a week-one estimate from a week-four estimate. At week two, for example, the week-two oil value fills slots three and four. [Shared LSTM code](../analysis/prog/model/C_onemodel/C_onemodel_LSTM.py)

**Week-Specific** trains four pooled LSTMs, one for each checkpoint. The week-one model uses only week-one columns, the week-two model uses weeks one and two, and so on. Each LSTM learns from the information available at its own checkpoint. At week two, the model sees the first two oil values and has no columns for weeks three and four. [Week-specific LSTM code](../analysis/prog/model/D_weekspecific/D_weekspecific_LSTM.py)

| Checkpoint | One-Model-Fits-All oil inputs | Week-Specific oil inputs |
|---|---|---|
| Week 1 | `[0.535, 0.535, 0.535, 0.535]` | `[0.535]` |
| Week 2 | `[0.535, 0.532, 0.532, 0.532]` | `[0.535, 0.532]` |
| Week 3 | `[0.535, 0.532, 0.425, 0.425]` | `[0.535, 0.532, 0.425]` |
| Week 4 | `[0.535, 0.532, 0.425, 0.374]` | `[0.535, 0.532, 0.425, 0.374]` |

## Weekly results

The table reports mean country RMSE from the submitted thesis.

| LSTM design | Week 1 | Week 2 | Week 3 | Week 4 |
|---|---:|---:|---:|---:|
| One-Model-Fits-All | 0.7857 | 0.7877 | 0.7820 | 0.7768 |
| Week-Specific | 0.7994 | 0.7983 | 0.8138 | 0.8006 |

The shared LSTM had lower mean RMSE at all four checkpoints. The archived Diebold–Mariano comparison joins forecasts without the week position. A valid test needs forecasts matched by country, month, and week position. [Thesis weekly results](../masters-thesis.pdf#page=51) · [Backtest design](hyperparameter-optimization.md#expanding-window-backtest)

## Calendar handling

The thesis describes moving Friday financial observations to Sunday to align with Google Trends dates. The archived panel code keeps Fridays unshifted. When a month has more than four weekly observations, the archived builder averages those after week three into the fourth slot. A strict week-four backtest would need an explicit date cutoff to prevent a fifth weekly observation from entering that slot. [Panel schemas](../analysis/data/README.md#final-panels)
