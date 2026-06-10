#!/usr/bin/env bash
# Cloud GPU gate: env setup -> full T0 -> throughput benchmark.
# Usage on a fresh AutoDL instance:  bash gates/gate_gpu.sh
set -e
cd "$(dirname "$0")/.."

# non-interactive SSH on AutoDL images doesn't source conda into PATH
if ! command -v python >/dev/null 2>&1; then
    export PATH=/root/miniconda3/bin:$PATH
fi
PY=$(command -v python || command -v python3)

if [ ! -d .venv-gpu ]; then
    "$PY" -m venv .venv-gpu
fi
source .venv-gpu/bin/activate
pip install -q -e . pytest

python - <<'EOF'
import warp as wp
wp.init()
assert any(d.is_cuda for d in wp.get_devices()), "no CUDA device visible"
print("devices:", wp.get_devices())
EOF

echo "== T0 gate (cuda) =="
python -m pytest tests -q

echo "== throughput =="
python scripts/bench.py --n 1000000 --steps 200 --device cuda | tee gate_bench.txt
python scripts/bench.py --n 10000000 --steps 50 --device cuda | tee -a gate_bench.txt

echo "GATE GREEN"
