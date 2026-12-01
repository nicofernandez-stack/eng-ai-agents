#!/usr/bin/env bash
# Build the kDB from the 30 library papers, one ingest each.
# Datasets and benchmarks go first, so the model papers that train on them find their rows.
# LIBERO-Plus (2510.13626) is left out: it is ingested last, for Submission 2.
# Usage: bash build_all.sh            (every paper)
#        bash build_all.sh 2405.12213  (start from this paper, to resume after a stop)

PAPERS=(
  2310.08864  # Open X-Embodiment
  2308.12952  # BridgeData V2
  2403.12945  # DROID
  2306.03310  # LIBERO
  2112.03227  # CALVIN
  2405.05941  # SIMPLER
  2212.06817  # RT-1
  2303.04137  # Diffusion Policy
  2304.13705  # ACT (ALOHA)
  2307.15818  # RT-2
  2405.12213  # Octo
  2406.09246  # OpenVLA
  2409.12514  # TinyVLA
  2410.07864  # RDT-1B
  2410.24164  # pi0
  2411.19650  # CogACT
  2412.10345  # TraceVLA
  2412.14058  # RoboVLMs
  2501.09747  # FAST
  2501.15830  # SpatialVLA
  2502.19645  # OpenVLA-OFT
  2503.14734  # GR00T N1
  2503.19757  # Dita
  2503.22020  # CoT-VLA
  2504.16054  # pi0.5
  2504.19854  # NORA
  2505.06111  # UniVLA
  2505.19789  # RL4VLA
  2506.01844  # SmolVLA
  2509.09674  # SimpleVLA-RL
)

set -o pipefail
export PYDANTIC_AI_NO_BANNER=1
mkdir -p logs
log="logs/build-$(date +%Y%m%d-%H%M).log"
started=${1:-}
failed=()
n=0
for id in "${PAPERS[@]}"; do
  n=$((n + 1))
  if [ -n "$started" ]; then
    [ "$id" = "$started" ] && started="" || continue
  fi
  echo "=== [$n/${#PAPERS[@]}] $id  $(date +%H:%M)" | tee -a "$log"
  if ! uv run kdb ingest "kdb/papers/$id.pdf" 2>&1 | tee -a "$log"; then
    failed+=("$id")
  fi
  if grep -q "daily limit\|refused the request" <(tail -5 "$log"); then
    echo "Stopped: the model server will not answer. Resume later with: bash build_all.sh $id" | tee -a "$log"
    break
  fi
done

echo "=== checks" | tee -a "$log"
uv run okf-validate kdb 2>&1 | tail -15 | tee -a "$log"
uv run okf-ground kdb 2>&1 | tail -15 | tee -a "$log"
[ ${#failed[@]} -gt 0 ] && echo "papers that failed: ${failed[*]}" | tee -a "$log"
echo "log: $log"
