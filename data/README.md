# Data dictionary: `firm_survey_sample.csv`

**This file is synthetic.** It was produced by `fsqca/simulate.py` (seed 7) and contains no real respondents or firms. It exists so that every notebook runs out of the box and so that the analysis can be validated against a *known* data-generating process.

150 rows, one per simulated firm.

| Column | Type | Description |
|---|---|---|
| `firm_id` | int | Row identifier |
| `people` | float, 1-7 | Driver score: people-related capability |
| `process` | float, 1-7 | Driver score: process-related capability |
| `technology` | float, 1-7 | Driver score: technology-related capability |
| `culture` | float, 1-7 | Driver score: organisational culture |
| `capability` | float, 1-7 | Outcome score: overall capability |
| `firm_size` | int | Employees (right-skewed) |
| `firm_age` | int | Years since founding (right-skewed) |
| `industry` | category | One of 8 mutually exclusive industries |
| `customer_type` | category | `B2B` or `B2C` |
| `revenue_source` | category | `products` or `services` |
| `dm_team_size` | int | Size of the digital-marketing team |
| `market_dynamism` | float, 1-7 | Perceived market volatility |

## Planted structure (used only for validation)

The outcome is generated from two sufficient configurations:

* `people * process`
* `process * technology * culture`

plus noise. Firm characteristics are linked to the configurations: firms following `people * process` tend to be larger, and firms following `process * technology * culture` tend to be younger and more often in technology. Because the truth is known, the notebooks can test whether the methods recover it.

## Using your own data

Replace the CSV with a file that has numeric driver and outcome columns (any bounded scale), then change the column names at the top of each notebook. Calibration anchors default to the 5th, 50th and 95th percentiles; set them from theory or external benchmarks if you can.
