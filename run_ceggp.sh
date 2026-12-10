#!/bin/sh

START=${1:?Usage: run_ceggp.sh START END DATASET [RULES] [EVALS] [FUNCTIONS]}
END=${2:?Usage: run_ceggp.sh START END DATASET [RULES] [EVALS] [FUNCTIONS]}
DATASET=${3:?Usage: run_ceggp.sh START END DATASET [RULES] [EVALS] [FUNCTIONS]}
RULES=${4:-none}
EVALS=${5:-50000}
FUNCTIONS=${6:-old}

mkdir -p "results_test/${DATASET}"

TIME_LOG="results_test/${DATASET}/time"
i=$START
while [ "$i" -le "$END" ]; do
    RUN_LOG="results_test/${DATASET}/run_${i}.csv"
    if command -v gtime >/dev/null 2>&1; then
        { gtime -f "Time: %E, Peak Memory: %M KB" \
            python -u ceggp.py "$DATASET" --rules "$RULES" --seed "$i" \
            --evals "$EVALS" --functions "$FUNCTIONS" >> "$RUN_LOG"; } \
            2>> "$TIME_LOG"
    else
        { /usr/bin/time python -u ceggp.py "$DATASET" --rules "$RULES" \
            --seed "$i" --evals "$EVALS" --functions "$FUNCTIONS" \
            >> "$RUN_LOG"; } 2>> "$TIME_LOG"
    fi
    i=$((i + 1))
done
