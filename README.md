# Zomato Order Intelligence Platform

End-to-end ML, Customer Intelligence, RAG Support Assistant, and FastAPI/MLOps system built on synthetic food-delivery data (seed 2026).

## Data Dictionary

### `data/orders.csv` (raw, deliberately dirty)

| Column | Meaning |
| --- | --- |
| `order_id` | Unique order identifier |
| `customer_id` | Foreign key joining to `data/customers.csv` |
| `restaurant_id` | Foreign key joining to `data/restaurants.csv` |
| `order_ts` | Order timestamp stored in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| `city` | Order city with inconsistent case, stray whitespace, and `"Bangalore"` spelling variants |
| `items` | Number of items in the basket (contains 25 impossible `0` rows in raw data) |
| `order_value_inr` | Basket value in INR; some rows stored as text (e.g., `INR 1,240`) |
| `distance_km` | Restaurant-to-customer delivery distance in km (contains missing and negative values in raw data) |
| `prep_time_min` | Kitchen preparation time in minutes (contains missing values) |
| `rider_load` | Orders already assigned to the rider (contains missing values) |
| `weather` | Weather condition (`clear`, `rain`, `heavy_rain`, or literal text `NA`) |
| `payment_mode` | Payment method (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | Binary indicator (`0`/`1`) for whether a promo code was applied |
| `delivery_time_min` | **Target for Part B Stage 1 (ETA regression)** in minutes |
| `cancelled` | **Target for Part B Stage 2 & 3 (cancellation classification)** (`0`/`1`) |
| `refund_issued` | Post-outcome binary indicator (`0`/`1`); excluded from models due to target leakage |

### Other Generated Data Files

- `data/restaurants.csv`: 240 restaurants with `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier` (1–3).
- `data/customers.csv`: 1,800 customers with `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share` (three latent behavioural segments for Part C).
- `data/interactions.csv`: Separate rating panel (`user_id`, `restaurant_id`, `rating` 1–5; ~92% sparse; `user_id` is independent of `customers.csv`).
- `data/tickets.csv`: 600 support tickets (`ticket_id`, `text`, `category` across 6 classes) used for Part D triage.
- `data/help_center.json`: 18 policy documents (`doc_id`, `text`) indexed for Part D RAG retrieval.
- `data/golden_set.json`: 16 evaluation questions paired with `expected_doc_id` for Part D retrieval and judge evaluation.
- `data/anomaly_truth.csv`: `order_id` list of the 120 injected abnormal baskets (25–39 items, INR 14,000–40,000) used solely to score Part C anomaly detectors.

## Reproduction Commands (In Order)

```bash
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partB_eta_model.py
PYTHONPATH=. python scripts/partB_cancel_risk.py
PYTHONPATH=. python scripts/partB_neural_challenger.py
PYTHONPATH=. python scripts/partC_customer_intelligence.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_support_assistant.py
PYTHONPATH=. python scripts/partD_support_assistant.py
