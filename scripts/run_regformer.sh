#!/usr/bin/env bash
# One command: prepare, train the base arm and the gate arm on the same budget, optionally the blind control, then
# score the falsifier. Nothing else is trained, and nothing is written outside $OUT.
#
#   DATASET=PEMS08 RAW=/path/PEMS08.npz ADJ=/path/adj_O8.pkl EPOCHS=60 SEED=0 ./scripts/run_pair.sh
#
# DATASET  PEMS08 (default), PEMS04, PEMS03        EPOCHS  per arm: 60 is the signal run, 300 the protocol
# SEED     one per invocation                        OUT     prepared data and run directories (default: runs)
# WARMUP   epochs the gate is held shut (default 7) RAMP    epochs over which it then opens (default 6)
# BLIND    1 (default) also trains the capacity-matched control
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src

DATASET=${DATASET:-PEMS08}; EPOCHS=${EPOCHS:-60}; SEED=${SEED:-0}; OUT=${OUT:-runs}
WARMUP=${WARMUP:-7}; RAMP=${RAMP:-6}; BLIND=${BLIND:-1}
RAW=${RAW:-}; ADJ=${ADJ:-}
PREP="$OUT/prepared-$(echo "$DATASET" | tr '[:upper:]' '[:lower:]')"
mkdir -p "$OUT"

if [ ! -f "$PREP/prepared.npz" ]; then
  echo "== preparing $DATASET -> $PREP"
  python3 -m regformer.prepare --dataset "$DATASET" --out "$PREP" ${RAW:+--raw "$RAW"} ${ADJ:+--adjacency "$ADJ"}
else
  echo "== reusing $PREP/prepared.npz"
fi

train () {   # $1 = arm, rest = extra flags; prints the run directory it allocated
  local arm="$1"; shift
  python3 -m regformer.train --prepared "$PREP" --arm "$arm" --run-dir "$OUT" --epochs "$EPOCHS" --seed "$SEED" "$@" \
    2> >(tee /dev/stderr >&2) | tee "$OUT/.last-$arm.log" | sed -n 's/^run id .* -> //p' | tail -1
}

echo "== base arm, $EPOCHS epochs, seed $SEED";   BASE=$(train base);   echo "   -> $BASE"
echo "== gate arm, $EPOCHS epochs, seed $SEED";   ARM=$(train regformer --regformer-warmup "$WARMUP" --regformer-ramp "$RAMP"); echo "   -> $ARM"
BLIND_ARG=()
if [ "$BLIND" = "1" ]; then
  echo "== blind control, same budget";          BLIND_RUN=$(train regformer_blind --regformer-warmup "$WARMUP" --regformer-ramp "$RAMP")
  echo "   -> $BLIND_RUN"; BLIND_ARG=(--blind-run "$BLIND_RUN")
fi

echo "== the falsifier"
python3 -m regformer.report --prepared "$PREP" --arm-run "$ARM" --base-run "$BASE" "${BLIND_ARG[@]}"
cat <<EOT

done. base: $BASE   gate: $ARM   report: $ARM/report.json

The report is a SIGNAL unless this was the released protocol at three seeds: its MAE is not a result, and the number
that counts is F1's interval, not the MAE.
EOT
