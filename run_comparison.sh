#!/bin/sh
set -eu

usage() {
    echo "Usage: run_comparison.sh START END DATASET [EVALS] [DE_BUDGET] [OUT_DIR]" >&2
}

START=${1:?}
END=${2:?}
DATASET=${3:?}
EVALS=${4:-50000}
DE_BUDGET=${5:-150}
DEFAULT_OUT="results_test/${DATASET}_comparison"
OUT_DIR=${6:-$DEFAULT_OUT}
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

case "$START:$END:$EVALS:$DE_BUDGET" in
    *[!0-9:]*)
        usage
        echo "START, END, EVALS, and DE_BUDGET must be positive integers." >&2
        exit 2
        ;;
esac
if [ "$START" -lt 1 ] || [ "$END" -lt "$START" ] \
    || [ "$EVALS" -lt 1 ] || [ "$DE_BUDGET" -lt 1 ]; then
    usage
    exit 2
fi

DATASET_OUT="$OUT_DIR/$DATASET"
mkdir -p "$DATASET_OUT/paper" "$DATASET_OUT/sat" \
    "$DATASET_OUT/more_functions" "$DATASET_OUT/tuned"

TIME_LOG="$DATASET_OUT/time"

run_arm() {
    arm=$1
    rules=$2
    functions=$3
    seed=$4
    run_log="$DATASET_OUT/$arm/run_${seed}.csv"
    if [ -e "$run_log" ]; then
        echo "Refusing to overwrite existing result: $run_log" >&2
        exit 1
    fi
    if command -v gtime >/dev/null 2>&1; then
        gtime -f "Time: %E, Peak Memory: %M KB" \
            python -u ceggp.py "$DATASET" --rules "$rules" \
            --functions "$functions" --seed "$seed" --evals "$EVALS" \
            > "$run_log" 2>> "$TIME_LOG"
    else
        /usr/bin/time python -u ceggp.py "$DATASET" --rules "$rules" \
            --functions "$functions" --seed "$seed" --evals "$EVALS" \
            > "$run_log" 2>> "$TIME_LOG"
    fi
}

i=$START
while [ "$i" -le "$END" ]; do
    # Paper baseline -> SAT: old function grammar, with/without exact SAT.
    run_arm paper none old "$i"
    run_arm sat exact old "$i"

    # SAT -> expanded grammar: keep SAT fixed, add the new image operators.
    run_arm more_functions exact new "$i"

    # Expanded grammar -> tuned: paired run seed, with DE over the same model.
    tuned_csv="$DATASET_OUT/tuned/run_${i}_tuned.csv"
    if [ -e "$tuned_csv" ]; then
        echo "Refusing to overwrite existing tuning: $tuned_csv" >&2
        exit 1
    fi
    python posttune_de.py "$DATASET_OUT/more_functions/run_${i}.csv" \
        --dataset "$DATASET" --seed "$i" --budget "$DE_BUDGET" \
        --csv-out "$tuned_csv" \
        > "$DATASET_OUT/tuned/run_${i}.log" 2>> "$TIME_LOG"

    i=$((i + 1))
done

echo "Comparison runs saved under $OUT_DIR"
python analyze_results.py "$OUT_DIR"
