#!/bin/sh
set -eu

usage() {
    echo "Usage: run_comparison.sh DATASET [EVALS] [DE_BUDGET] [OUT_DIR]" >&2
    echo "   or: run_comparison.sh START END DATASET [EVALS] [DE_BUDGET] [OUT_DIR]" >&2
}

case "${1:-}" in
    "")
        usage
        exit 2
        ;;
    *[!0-9]*)
        START=1
        END=30
        DATASET=$1
        EVALS=${2:-50000}
        DE_BUDGET=${3:-150}
        DEFAULT_OUT="results_test/${DATASET}_comparison"
        OUT_DIR=${4:-$DEFAULT_OUT}
        ;;
    *)
        START=$1
        END=${2:?}
        DATASET=${3:?}
        EVALS=${4:-50000}
        DE_BUDGET=${5:-150}
        DEFAULT_OUT="results_test/${DATASET}_comparison"
        OUT_DIR=${6:-$DEFAULT_OUT}
        ;;
esac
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
mkdir -p "$DATASET_OUT/sat" "$DATASET_OUT/more_functions" "$DATASET_OUT/tuned"

TIME_LOG="$DATASET_OUT/time"
OLD_FUNCTIONS=old
NEW_FUNCTIONS=new

run_arm() {
    arm=$1
    rules=$2
    functions=$3
    seed=$4
    run_log="$DATASET_OUT/$arm/run_${seed}.csv"
    if [ -e "$run_log" ]; then
        if grep -q '^Final test score:' "$run_log"; then
            echo "[$arm] seed $seed already complete; reusing $run_log"
            return 0
        fi
        echo "[$arm] restarting incomplete seed $seed; overwriting $run_log" >&2
    fi
    echo "[$arm] starting independent run seed $seed"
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
    # SAT-only baseline using the old function set.
    run_arm sat exact "$OLD_FUNCTIONS" "$i"

    # Keep SAT fixed and add denoisers, CLAHE, adaptive thresholding,
    # LBP/GLCM texture operators, and bilateral filtering.
    run_arm more_functions exact "$NEW_FUNCTIONS" "$i"

    # Expanded grammar -> tuned: paired run seed, with DE over the same model.
    tuned_csv="$DATASET_OUT/tuned/run_${i}_tuned.csv"
    tuned_curve="${tuned_csv%.csv}_convergence.csv"
    if [ -e "$tuned_csv" ] && [ -e "$tuned_curve" ]; then
        echo "[tuned] seed $i already complete; reusing $tuned_csv"
    else
        for partial in "$tuned_csv" "$tuned_curve"; do
            if [ -e "$partial" ]; then
                echo "[tuned] overwriting incomplete file $partial" >&2
            fi
        done
        echo "[tuned] starting DE tuning for seed $i"
        python posttune_de.py "$DATASET_OUT/more_functions/run_${i}.csv" \
            --dataset "$DATASET" --seed "$i" --budget "$DE_BUDGET" \
            --csv-out "$tuned_csv" \
            > "$DATASET_OUT/tuned/run_${i}.log" 2>> "$TIME_LOG"
    fi

    i=$((i + 1))
done

echo "Comparison runs saved under $OUT_DIR"
python analyze_results.py "$OUT_DIR"
