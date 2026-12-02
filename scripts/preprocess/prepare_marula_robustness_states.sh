#!/usr/bin/env bash
# Build the three frozen state-only lifecycle variants used by robustness tests.
set -euo pipefail

ROOT="${ROOT:-$(pwd)}"
PY="${PY:?PY is required}"
FORMAL="${FORMAL:-$ROOT/artifacts/marula_protocol/staging/formal}"
INIT="${INIT:-$ROOT/artifacts/marula_protocol/staging/init}"
ABLATION="${ABLATION:-$ROOT/artifacts/marula_protocol/marula_ablation}"
OUT="${OUT:-$ROOT/artifacts/marula_protocol/robustness_states}"
PARTITION="$ABLATION/partitions/canonical.json"
FULL="$ABLATION/variants/full_marula/shared.pt"
ALIGNED="$ABLATION/variants/full_marula/without_Orange.pt"
NAIVE="$OUT/naive_subtract_orange/shared.pt"
BASE="$INIT/Alameda_init_state.pt"

test -s "$PARTITION"
test -s "$FULL"
test -s "$ALIGNED"
test -s "$BASE"
test ! -e "$OUT/COMPLETE"
mkdir -p "$OUT/retain" "$OUT/unlearn_orange" "$OUT/naive_subtract_orange"

export PYTHONPATH="$ROOT/code"
if [ ! -s "$NAIVE" ]; then
  "$PY" -m model_merging.cli unlearn-subtract \
    --merged "$FULL" --base "$BASE" --target "$FORMAL/state/Orange.pt" \
    --partition-json "$PARTITION" --output "$NAIVE"
fi

for variant in retain unlearn_orange naive_subtract_orange; do
  case "$variant" in
    retain) shared="$FULL" ;;
    unlearn_orange) shared="$ALIGNED" ;;
    naive_subtract_orange) shared="$NAIVE" ;;
  esac
  for city in Alameda Contra_Costa Orange; do
    output="$OUT/$variant/${city}_state.pt"
    if [ ! -s "$output" ]; then
      "$PY" -m model_merging.cli rebuild-city \
        --merged-shared "$shared" --city-checkpoint "$FORMAL/state/$city.pt" \
        --partition-json "$PARTITION" --output "$output"
    fi
  done
done

touch "$OUT/COMPLETE"
echo "MARULA_ROBUSTNESS_STATES_COMPLETE output=$OUT"
