#!/usr/bin/env bash
# Full pipeline, in the order used for the reported run. Needs: pip install -e ".[models]".
# GGUF is the path of the generator file (Qwen2.5-1.5B-Instruct Q4_K_M, see configs/default.yaml).
set -euo pipefail
: "${GGUF:?set GGUF to the path of qwen2.5-1.5b-instruct-q4_k_m.gguf}"
mpc download
mpc synth --model-path "$GGUF"
mpc build-data
mpc guard-check
mpc extract --part sel
mpc embed --part pre
mpc guards --kind qwen3guard --splits dev_sel,dev_stack,cal
mpc guards --kind harmaug --splits dev_sel,dev_stack,cal
mpc select
mpc extract --part traincal
mpc fit                       # fits, scores dev and calibration, locks thresholds
# The test split is scored only after the locked file is committed (see DESIGN.md, section 9).
echo "locked and committed on $(date -u +%F)" > results/amendment_committed.txt
mpc extract --part test
mpc embed --part test
mpc guards --kind qwen3guard --splits test
mpc guards --kind harmaug --splits test
mpc score-test
mpc latency
mpc reproduce
