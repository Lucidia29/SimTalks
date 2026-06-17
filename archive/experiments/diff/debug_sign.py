"""Localize the tape-gradient sign flip seen in poc1: progressively complex
cases, each comparing tape gradient vs central FD of the same program."""

import numpy as np
import warp as wp

wp.init()


@wp.kernel
def k_linear(kn: wp.array(dtype=float), loss: wp.array(dtype=float)):
    loss[0] = -2.0 * kn[0]


@wp.kernel
def k_accum(v: wp.array2d(dtype=wp.vec3), kn: wp.array(dtype=float),
            s: int, dt: float):
    i = wp.tid()
    v[s + 1, i] = v[s, i] + wp.vec3(kn[0] * dt, 0.0, 0.0)


@wp.kernel
def k_spring(x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3),
             kn: wp.array(dtype=float), s: int, dt: float):
    i = wp.tid()
    j = 1 - i
    d = x[s, i] - x[s, j]
    fi = -kn[0] * d                      # always-on attractive spring
    vi = v[s, i] + fi * dt
    v[s + 1, i] = vi
    x[s + 1, i] = x[s, i] + vi * dt


@wp.kernel
def k_spring_branch(x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3),
                    kn: wp.array(dtype=float), s: int, dt: float):
    i = wp.tid()
    j = 1 - i
    d = x[s, i] - x[s, j]
    dist = wp.length(d)
    fi = wp.vec3(0.0, 0.0, 0.0)
    if dist < 0.2:
        n = d / dist
        delta = 0.2 - dist
        fi = kn[0] * delta * n           # repulsive overlap spring
    vi = v[s, i] + fi * dt
    v[s + 1, i] = vi
    x[s + 1, i] = x[s, i] + vi * dt


@wp.kernel
def read_loss(v: wp.array2d(dtype=wp.vec3), s: int,
              loss: wp.array(dtype=float)):
    loss[0] = v[s, 0][0]


def case1():
    def run(knv, grad):
        kn = wp.array([knv], dtype=float, requires_grad=grad)
        loss = wp.zeros(1, dtype=float, requires_grad=grad)
        if grad:
            tape = wp.Tape()
            with tape:
                wp.launch(k_linear, dim=1, inputs=[kn, loss])
            tape.backward(loss=loss)
            return float(loss.numpy()[0]), float(kn.grad.numpy()[0])
        wp.launch(k_linear, dim=1, inputs=[kn, loss])
        return float(loss.numpy()[0]), None
    _, g = run(3.0, True)
    fd = (run(3.0 + 0.1, False)[0] - run(3.0 - 0.1, False)[0]) / 0.2
    print(f"case1 linear:        tape={g:+.6e}  fd={fd:+.6e}")


def run_steps(kernel, n_steps, knv, grad, x0=None, dt=1e-3):
    v0 = np.zeros((n_steps + 1, 2, 3), dtype=np.float32)
    if x0 is None:
        x0a = np.zeros((n_steps + 1, 2, 3), dtype=np.float32)
    else:
        x0a = np.zeros((n_steps + 1, 2, 3), dtype=np.float32)
        x0a[0] = x0
    x = wp.array(x0a, dtype=wp.vec3, requires_grad=grad)
    v = wp.array(v0, dtype=wp.vec3, requires_grad=grad)
    kn = wp.array([knv], dtype=float, requires_grad=grad)
    loss = wp.zeros(1, dtype=float, requires_grad=grad)
    needs_x = kernel is not k_accum

    def launch_all():
        for s in range(n_steps):
            if needs_x:
                wp.launch(kernel, dim=2, inputs=[x, v, kn, s, dt])
            else:
                wp.launch(kernel, dim=2, inputs=[v, kn, s, dt])
        wp.launch(read_loss, dim=1, inputs=[v, n_steps, loss])

    if grad:
        tape = wp.Tape()
        with tape:
            launch_all()
        tape.backward(loss=loss)
        return float(loss.numpy()[0]), float(kn.grad.numpy()[0])
    launch_all()
    return float(loss.numpy()[0]), None


def fd_of(kernel, n_steps, knv, x0=None, h=1e-2):
    lp, _ = run_steps(kernel, n_steps, knv + h, False, x0)
    lm, _ = run_steps(kernel, n_steps, knv - h, False, x0)
    return (lp - lm) / (2.0 * h)


def main():
    case1()

    n = 10
    _, g = run_steps(k_accum, n, 2.0, True)
    fd = fd_of(k_accum, n, 2.0)
    print(f"case2 accum chain:   tape={g:+.6e}  fd={fd:+.6e}  "
          f"exact={n * 1e-3:+.6e}")

    x0 = np.zeros((2, 3), dtype=np.float32)
    x0[0, 0] = -0.5
    x0[1, 0] = +0.5
    _, g = run_steps(k_spring, 10, 2.0, True, x0)
    fd = fd_of(k_spring, 10, 2.0, x0)
    print(f"case3 pair spring:   tape={g:+.6e}  fd={fd:+.6e}")

    x0b = np.zeros((2, 3), dtype=np.float32)
    x0b[0, 0] = -0.09
    x0b[1, 0] = +0.09                     # overlapping (dist=0.18 < 0.2)
    _, g = run_steps(k_spring_branch, 10, 2.0, True, x0b)
    fd = fd_of(k_spring_branch, 10, 2.0, x0b)
    print(f"case4 branch spring: tape={g:+.6e}  fd={fd:+.6e}")


if __name__ == "__main__":
    main()
