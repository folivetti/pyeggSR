#!/usr/bin/env bash
set -euo pipefail

# Pinned upstream revisions used by this study harness.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/baselines"

PYCGP="$ROOT/baselines/pyCGP"
if [[ ! -d "$PYCGP/.git" ]]; then
    git clone https://github.com/scussatb/pyCGP "$PYCGP"
fi
git -C "$PYCGP" fetch --quiet origin fdbaec07400185b45957107c57bb677ca661d5c4
git -C "$PYCGP" checkout --quiet fdbaec07400185b45957107c57bb677ca661d5c4

W2S="$ROOT/baselines/w2s"
if [[ ! -d "$W2S/.git" ]]; then
    git clone --filter=blob:none --sparse https://github.com/IVRL/w2s "$W2S"
fi
git -C "$W2S" fetch --quiet origin 43e5a8c9b40947630f26443701aff3e5272d8662
git -C "$W2S" checkout --quiet 43e5a8c9b40947630f26443701aff3e5272d8662
git -C "$W2S" sparse-checkout set data/normalized

cat <<'EOF'
Baselines checked out:
  pyCGP: scussatb/pyCGP @ fdbaec07400185b45957107c57bb677ca661d5c4
  W2S:   IVRL/w2s    @ 43e5a8c9b40947630f26443701aff3e5272d8662

Install optional runtime dependencies in your project environment if needed:
  python -m pip install mahotas scikit-image

Prepare the W2S avg1 -> avg400 denoising task:
  python study_runners/prepare_w2s.py
EOF
