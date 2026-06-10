#!/usr/bin/env bash
# Cloud GPU gate: env setup -> full T0 -> throughput benchmark.
# Usage on a fresh AutoDL instance:  bash gates/gate_gpu.sh
set -e
cd "$(dirname "$0")/.."

# Ensure a Python >=3.10 environment. AutoDL base images ship miniconda
# (sometimes with a py3.8 base), so prefer a dedicated conda env; fall back
# to venv if the host python is already new enough.
if [ -f /root/miniconda3/etc/profile.d/conda.sh ]; then
    source /root/miniconda3/etc/profile.d/conda.sh
    conda activate dem 2>/dev/null || conda create -y -n dem python=3.11
    conda activate dem
else
    if ! command -v python >/dev/null 2>&1; then
        export PATH=/root/miniconda3/bin:$PATH
    fi
    PY=$(command -v python || command -v python3)
    [ -d .venv-gpu ] || "$PY" -m venv .venv-gpu
    source .venv-gpu/bin/activate
fi
python -c "import sys; assert sys.version_info[:2]>=(3,10), sys.version"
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
