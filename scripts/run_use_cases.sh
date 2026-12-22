#!/usr/bin/env bash
# Run every use case and write the reports that the documentation quotes to docs/results/.
# Usage: scripts/run_use_cases.sh [name ...]     (no name runs all of them)
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
out=docs/results
mkdir -p "$out" models

mlyd() { uv run --frozen mlyd "$@"; }
data() { uv run --frozen python scripts/get_data.py "$1"; }
train() { # config-name
  mlyd train --config "use_cases/$1.yaml" --out "models/$1" --force > /dev/null
  cp "models/$1/report.md" "$out/$1.md"
}

churn() {
  data churn
  mlyd check --config use_cases/churn.yaml > "$out/churn_check.md"
  train churn
  mlyd train --config use_cases/churn.yaml --duplicates keep --out models/churn_split_copies --force > /dev/null
  cp models/churn_split_copies/report.md "$out/churn_split_copies.md"
}
house_prices() { data house_prices; train house_prices; }
customer_segments() {
  data wholesale
  train customer_segments
  mlyd predict --model models/customer_segments --data data/wholesale.csv --keep channel --out models/segments.csv
}
shuttle_faults() { data shuttle; train shuttle_faults; }
chip_faults() {
  data secom
  train chip_faults_anomaly
  train chip_faults_supervised
  train chip_sensors_reduce
}
spam() {
  data sms
  mlyd compare --config use_cases/spam_label_budget.yaml > "$out/spam_label_budget.md"
  train spam_few_labels
  mlyd evaluate --model models/spam_few_labels --data data/sms_new.csv > "$out/spam_new_messages.md"
  # Force self-training, to see on new messages whether leaving it out was right.
  mlyd train --config use_cases/spam_few_labels.yaml --models self_training --out models/spam_self_training --force > /dev/null
  mlyd evaluate --model models/spam_self_training --data data/sms_new.csv > "$out/spam_new_messages_self_training.md"
}
bike_demand() {
  data bikes
  mlyd check --data data/bikes.csv --target cnt > "$out/bike_check.md"
  mlyd lags --data data/bikes.csv --time timestamp --column cnt --lags 24h 48h 168h --out data/bikes_lags.csv
  train bike_demand
}
bank_marketing() {
  data bank
  mlyd check --data data/bank.csv --target y > "$out/bank_check.md"
  # What the column that leaks the outcome would have done to the score.
  mlyd compare --data data/bank.csv --target y --models boosting_small > "$out/bank_with_leak.md"
  train bank_marketing
}

all=(churn house_prices customer_segments shuttle_faults chip_faults spam bike_demand bank_marketing)
[ $# -eq 0 ] && set -- "${all[@]}"
for name in "$@"; do
  start=$SECONDS
  "$name"
  echo "== $name finished in $((SECONDS - start)) s"
done
