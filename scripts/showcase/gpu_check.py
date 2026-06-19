"""Cloud GPU environment + determinism probe (no deck needed).

Run first via cloud_run to verify the path end to end before the large 300k
screw run:
  1. CUDA is visible and Warp initialises on the instance
  2. simtalks's Hertz contact kernel runs on the GPU
  3. two identical GPU runs agree BITWISE (atomic-free reduction) -- the
     showcase selling point, now proven on the GPU (not just CPU)

    python scripts/cloud_run.py --ref feat/vv \
        --cmd "python scripts/showcase/gpu_check.py" --timeout 900
"""
import numpy as np
import warp as wp

wp.init()

from simtalks.particle.engine import DEMSolver


def run():
    rng = np.random.default_rng(0)
    sim = DEMSolver(n=3000, radius=0.005, mass=1.3e-3,
                 box_lo=(0, 0, 0), box_hi=(0.3, 0.3, 0.3),
                 model="hertz", e_star=1e7, nu=0.3, beta=0.5, mu=0.3,
                 open_faces=(False,) * 6, gravity=(0.0, 0.0, -9.81),
                 device="cuda")
    sim.set_state(x=rng.uniform(0.03, 0.27, (3000, 3)),
                  v=np.zeros((3000, 3)))
    for _ in range(800):
        sim.step(1e-5)
    return sim.get_state()


def main():
    print("cuda device count:", wp.get_cuda_device_count())
    a = run()
    b = run()
    dx = float(np.abs(a[0] - b[0]).max())
    dv = float(np.abs(a[1] - b[1]).max())
    ok = (dx == 0.0 and dv == 0.0)
    print(f"GPU double-run: max|dx|={dx:.3e} m  max|dv|={dv:.3e} m/s  "
          f"bitwise={'YES' if ok else 'NO'}")
    print("GPU_CHECK_PASS" if ok else "GPU_CHECK_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
