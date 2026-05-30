# Dynamic Demand Forecasting & Inventory Optimization

A production-ready Python system that predicts product demand and recommends
optimal reorder quantities for multi-warehouse inventory.

## What it does

Given two inputs — historical sales and a current inventory snapshot — the system,
for every product/warehouse pair:

- **Forecasts demand** over a configurable horizon, accounting for weekly seasonality.
- **Computes safety stock** sized to hit a target service level (e.g. avoid stockouts 95% of the time).
- **Recommends when and how much to reorder** (reorder point and reorder quantity).
- **Flags data quality issues** (imputed gaps, insufficient history) rather than failing silently.

Results are returned as structured JSON.

## How it's organized

| Layer | Responsibility |
|-------|----------------|
| `config.py` | Typed, validated configuration |
| `validation/` | Strict input data contract checks |
| `repository/` | File input/output only |
| `forecasting/` | Forecast models (Holt-Winters + naive fallback) |
| `optimization/` | Pure inventory math (safety stock, reorder point) |
| `service/` | Orchestrates the full pipeline |
| `tests/` | Test suite covering healthy, sparse, and messy data |

## Requirements

- Python 3.10+
- pandas, numpy, scipy, statsmodels, pydantic, pytest

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scipy statsmodels pydantic pytest
```

## Running the tests

```bash
pytest tests -q
```

## Quick example

```python
from demand_forecasting import ForecastConfig, ForecastingService

config = ForecastConfig(
    forecast_horizon_days=14,
    target_service_level=0.95,
    holding_cost_per_unit_day=0.1,
)
result = ForecastingService(config).run(sales_history, inventory_snapshot)
print(result.to_json())
```

## Notes & limitations

- The 95% forecast bounds are an approximation based on in-sample residuals;
  they do not account for model parameter uncertainty.
- The model does not currently forecast known *future* promotions — it learns
  only from historical patterns.
