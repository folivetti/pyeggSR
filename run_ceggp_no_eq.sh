#!/bin/sh

START=${1:?Usage: run_ceggp_no_eq.sh START END DATASET [EVALS] [FUNCTIONS]}
END=${2:?Usage: run_ceggp_no_eq.sh START END DATASET [EVALS] [FUNCTIONS]}
DATASET=${3:?Usage: run_ceggp_no_eq.sh START END DATASET [EVALS] [FUNCTIONS]}
EVALS=${4:-50000}
FUNCTIONS=${5:-old}

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec sh "$SCRIPT_DIR/run_ceggp.sh" \
    "$START" "$END" "$DATASET" none "$EVALS" "$FUNCTIONS"
