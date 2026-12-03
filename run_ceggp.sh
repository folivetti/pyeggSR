#!/bin/bash

START=${1:?Usage: run_ceggp.sh START END DATASET [RULES]}
END=${2:?Usage: run_ceggp.sh START END DATASET [RULES]}
DATASET=${3:?Usage: run_ceggp.sh START END DATASET [RULES]}
RULES=${4:-exact}

mkdir -p "results_test/${DATASET}"

# GNU time is named gtime on many macOS installations. Fall back to the
# platform time command without GNU-only formatting options.
if command -v gtime >/dev/null 2>&1; then
    TIME_CMD=(gtime -f "Time: %E, Peak Memory: %M KB")
else
    TIME_CMD=(/usr/bin/time)
fi

for ((i=START; i<=END; i++));
do
	{ "${TIME_CMD[@]}" python ceggp.py "${DATASET}" --rules "${RULES}" --seed "${i}" >> "results_test/${DATASET}/run_${i}.csv"; } 2>> "results_test/${DATASET}/time"
done
