# Shared contracts

These JSON Schemas freeze the interfaces between Member A (ingest and API),
Member B (estimates and forecasts) and Member C (decision engine and frontend).

| Contract | Owner | Produces | Schema |
| --- | --- | --- | --- |
| Estimate | Member B | `qc-and-estimate` Lambda, `GET /v1/grounds/{id}/estimate`, DynamoDB `GROUND#<id> / EST#LATEST` | [`estimate.schema.json`](estimate.schema.json) |
| Forecast | Member B | `forecast` Lambda, DynamoDB `GROUND#<id> / FCST#<issued>#<target>` | [`forecast.schema.json`](forecast.schema.json) |

A **Reading** contract and a **Recommendation** contract are owned by Member A and
Member C. Telemetry UI events use the `ui_event` shape from the work plan.

## Rules

- Every payload carries `schema_version` (currently `1.0`) and `correlation_id`.
- Change approval from all three members is required. Bump `schema_version` and
  update the schema file and the producing code together.
- `estimate.pm25_mean` must lie between `p10` and `p90`, and forecast
  `p10 <= p50 <= p90`. JSON Schema cannot express this ordering, so the
  producing code and the contract tests enforce it.
- All timestamps are ISO 8601 UTC strings ending in `Z`.
- No bare value is served without uncertainty and data age.

## Validation

```bash
.venv/Scripts/python.exe -m pytest ml/tests/test_contracts.py -q
```

`ml/airwindow_ml/contracts.py` validates payloads against these schemas and
normalises timestamps. The Lambda handlers call it before every write.
