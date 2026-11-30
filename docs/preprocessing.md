# Data and preprocessing

The model panel covers 15 G20 economies from January 2005 through September 2025. The source inputs and intermediate files are private. [Local input formats and validation checks](../analysis/data/README.md)

## Data sources

| Input | Source and coverage |
|---|---|
| Search interest | Google Trends Explore CSV exports collected with Python and PyAutoGUI. Overlapping weekly windows provide the predictors, and a longer monthly export provides the normalization reference. The analyzed set contains 183 categories and 53 topics per country. |
| Financial markets | Yahoo Finance and Stooq supply domestic exchange rates and equity indices, plus global oil, copper, gold, VIX, and U.S. 10-year Treasury yields. The thesis uses a separate Investing.com export for the South African benchmark. |
| Inflation target | OECD monthly year-on-year CPI inflation, supplemented with privately collected Russian observations after early 2022. |

## Google Trends

Google Trends normalizes each query window to a 0–100 search-intensity index. The same underlying search activity can have different index values in two downloads because each window has its own normalization.

| Step | What it does | Code |
|---|---|---|
| Splice weekly windows | Interpolate the monthly reference onto weekly dates, rescale overlapping weekly chunks to that reference, and average duplicates. | [1_splice.py](../analysis/prog/prep/gt/1_splice.py) |
| Adjust structural breaks | Estimate multiplicative corrections around documented changes in January 2011, January 2016, and January 2022 using observations before and after each break. | [2_breakadj.py](../analysis/prog/prep/gt/2_breakadj.py) |
| Denoise selectively | Tune cubic smoothing splines with time-ordered prediction errors and apply smoothing to high-error series. | [3_denoise.py](../analysis/prog/prep/gt/3_denoise.py) |
| Remove the shared trend | Log-transform each series, extract smooth trends with a Hodrick–Prescott filter, and use the first principal component within each country to estimate the common trend. | [4_detrend.py](../analysis/prog/prep/gt/4_detrend.py) |
| Transform for seasonality | Apply year-over-year log differences to category series and a log transformation to topic series. | [5_logdiff.py](../analysis/prog/prep/gt/5_logdiff.py) |

### Splicing overlapping windows

Figure 2 shows how the spliced weekly U.S. Shopping series follows the monthly reference. The shaded bands mark overlaps between adjacent download windows.

<p align="center">
  <img src="figures/google-trends-splicing.png" alt="U.S. Shopping search interest showing the spliced weekly series, monthly reference, and shaded overlap periods." width="85%">
</p>

### Adjusting structural breaks

Figure 3 compares the raw and adjusted U.S. Shopping series. The dashed lines mark the January 2011, 2016, and 2022 breaks used to rescale the series.

<p align="center">
  <img src="figures/google-trends-break-adjustment.png" alt="Raw and break-adjusted U.S. Shopping search interest with the three break dates marked." width="85%">
</p>

### Removing the common trend

Figure 4 compares raw and detrended U.S. search categories. The bottom panel shows the first principal component used to estimate the common trend.

<p align="center">
  <img src="figures/google-trends-detrending.png" alt="Three panels showing raw U.S. search categories, detrended categories, and the estimated common trend." width="85%">
</p>

Each stage writes a checkpoint that the next stage can inspect. Google Trends sampling can vary across downloads even when the query settings match. The archived break adjustment and detrending can draw on observations after a backtest date. A point-in-time rerun needs transformations that use only data available at each forecast origin.

## Financial markets and inflation

- The financial pipeline samples daily market observations on Fridays, forward-fills gaps within country, and computes 52-week log differences. It combines domestic equity indices and exchange rates with global commodity and financial indicators. [Financial preparation](../analysis/prog/prep/financial/financial.py)
- The inflation pipeline harmonizes OECD monthly year-on-year CPI series, validates and merges a supplementary Russian series, and normalizes country and month identifiers. [Inflation preparation](../analysis/prog/prep/financial/inflation.py)

The market script's forward fill has no gap limit, so provider outages can leave stale observations in the panel. The script can also fall back to the EZA ETF when the South African benchmark export is missing. Check usable coverage by country and series before building the panel.

The prepared weekly predictors and monthly inflation target meet at the panel-construction stage. [MIDAS and weekly tracking](midas.md)
