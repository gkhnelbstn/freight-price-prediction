# Freight price prediction

[![CI](https://github.com/gkhnelbstn/freight-price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/gkhnelbstn/freight-price-prediction/actions/workflows/ci.yml)

<p>
<picture><source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/hero-tall-dark.svg"><source media="(max-width: 600px)" srcset="docs/img/hero-tall-light.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-wide-dark.svg"><img src="docs/img/hero-wide-light.svg" width="100%" alt="2,036 real shipments sorted by predicted freight cost, each drawn at its actual cost over the predicted P10 to P90 range. Nearly three in four fall inside the range."></picture>
</p>

A freight cost model trained on 5,963 real shipments. It answers with a range (P10, P50, P90), watches its own inputs for drift, and only replaces the model in production when the new one scores better.

## Results

The model was built on shipments up to 2012 and tested on the 2,036 that came after. The baseline is a rate card: the usual price per kg for each mode, times the weight.

| Mode | Shipments | Rate card error | Model error | Actual cost inside the range |
|:--|--:|--:|--:|--:|
| All | 2,036 | $12,695 | **$7,543** | 73% |
| Air | 1,259 | $8,113 | **$5,998** | 76% |
| Truck | 573 | $11,965 | **$6,957** | 78% |
| Air charter | 152 | $55,570 | **$19,776** | 36% |
| Ocean | 52 | **$6,351** | $15,658 | 56% |

Errors are mean absolute errors. The model cuts the rate card's error by 41% overall, but it **loses on ocean freight**, where it had too few shipments to learn from. The range was built to hold 80% of shipments and holds 73%. The drift check shows why: the mix of countries and factories moved after training.

## Run it

```bash
docker compose up --build    # MLflow on :5000, trains, then the API on :8000
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "country": "Nigeria", "shipment_mode": "Air", "vendor_inco_term": "N/A - From RDC",
  "fulfill_via": "From RDC", "origin": "Aurobindo Unit III, India", "product_group": "ARV",
  "weight_kg": 1500, "line_value_usd": 120000, "line_quantity": 4000}'
```

```json
{"p10": 4433.07, "p50": 9223.88, "p90": 23491.72, "currency": "USD", "model_version": "1", "unseen": []}
```

## Read more

- [The data, and what the model is allowed to see](docs/details.md#the-data)
- [How the ranges are calibrated](docs/details.md#the-ranges) and [how drift triggers retraining](docs/details.md#drift-and-retraining)
- [Full results](reports/results.md), rebuilt by CI, which fails if they change
- [Run it without Docker](docs/details.md#run-it-without-docker)

The shipments are USAID's public domain data; [data/README.md](data/README.md) says where the file comes from. MIT licensed.
