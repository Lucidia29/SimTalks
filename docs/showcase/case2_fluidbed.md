# Showcase Case 2 — Gas–Solid Fluidised Bed (two-way CFD-DEM)

> One-page demonstrator of the **multiphysics-coupling moat**: particles and
> fluid exchange momentum both ways, and the bed *visibly fluidises* — it
> lifts, expands, and is carried by the flow, with the textbook pressure-drop
> signature recovered quantitatively.

## What it shows

A bed of spheres sits on a distributor; gas/liquid is pushed up through it at
superficial velocity `u_s`. As `u_s` rises the classic fluidisation curve
appears:

- **fixed-bed branch** (`u_s < U_mf`): the bed is packed and static; the
  pressure drop `Δp` follows the **Ergun** equation (rises with `u_s`);
- **minimum fluidisation** `U_mf`: the knee where the rising Ergun line meets
  the bed's buoyant weight per unit area;
- **fluidised plateau** (`u_s > U_mf`): `Δp` saturates at exactly the bed
  weight per unit area `W/A = N Vₚ (ρ_p − ρ_f) g / A` — the defining force
  balance — while the bed expands and the grains circulate.

This is the canonical CFD-DEM validation case (the one Geldart/Gidaspow-era
fluidisation work is judged against), so getting both the *number* (plateau =
bed weight) and the *picture* (a bed that lifts) is the strong, legible
endorsement of two-way coupling.

## Method (built on the validated T0-17 closure)

| stage | what | module |
|---|---|---|
| P2G | CIC/trilinear volume split → cell porosity `ε` + particle-velocity field; **atomic-free gather** (bit-level reproducible) | `coupling/fluid_dem.py` |
| CFD | locally-averaged two-phase incompressible N-S, Patankar point-implicit drag, variable-coefficient `∇·(ε∇p)` projection, open outlet; subcycled (`dt_CFD = n_sub·dt_DEM`) | `fluid/two_phase.py`, `fluid/poisson_gmg.py` |
| G2P | per-particle `F = β_F Vₚ (u_f − v_i) − Vₚ ∇p` (Gidaspow drag + buoyancy), trilinear sample | `coupling/fluid_dem.py` |

Gidaspow closure (Ergun `ε<0.8` / Wen-Yu `ε≥0.8`); the per-particle
coefficient is written in the **multiplicative `β_F = β/(1−ε)` form** so no
voidage denominator survives on the force path (G-6), and the Wen-Yu branch
uses the **pre-cancelled `18μ/d²·(1+0.15 Re^0.687)·ε^−2.65`** form (the
`24/Re·speed` product never forms → no fp32 cancellation; calibration leaf for
the drag-inversion case 4b). Closure constants live in one shared `params`
block read by *both* the fluid-side `β` and the particle-side force, so a
recalibrated leaf stays consistent across the phases (E-INFO-1/2).

## V&V (local CPU, gated — `tests/test_showcase_case2.py`)

Logic + small-bed anchors at a resolved scale (the `medium` preset = the same
2048-sphere, 4-cell-deep bed T0-17 closes to **0.8 %**); accuracy of the
closure itself is pinned by T0-17, here the anchors are checked at logic-level
tolerances:

- fixed-bed `Δp` (sub-`U_mf`) on the **Ergun** line, bed static;
- fluidised `Δp` (super-`U_mf`) at the **bed-weight plateau** `W/A`, bed
  expanded, **zero porosity clamps** (resolved);
- `U_mf` knee recovered from the swept curve within a factor of the Ergun
  prediction;
- **double-run bit-identical** (atomic-free P2G → T0-16 determinism in the
  two-way loop);
- **redline `open_faces = WALLS_ALL`**: an enclosed bed retains every
  particle — an open outflow face would silently drain it (the EDEM-outflow
  pitfall).

## Presentable figures (cloud GPU — A runs, see scale table)

- **`dp_vs_us.png`** — full `Δp`–`u_s` curve: fixed-bed linear segment →
  `U_mf` knee → fluidised plateau, with the Ergun line and `W/A` overlaid.
- **two-state visualisation** — `state_sub.*` (packed, static) vs
  `state_super.*` (lifted, expanded, grains coloured by speed), exported as
  ParaView `.vtp` + raw `.npz`; A renders the side-by-side / animation.

## Running

```powershell
# local logic + figures at the gate scale (a few minutes, CPU)
python scripts/showcase/case2_fluidbed.py --scale small --out out/case2
# presentable scale on the cloud GPU (A; Rui starts the instance)
python scripts/showcase/case2_fluidbed.py --scale big --device cuda --out out/case2_big
```

### Scale presets (`row = 2n` → ~8 spheres/cell; bed ≥ 4 cells deep to
fluidise)

| preset | grid `n` | spheres | use |
|---|---|---|---|
| `tiny` | 4 | 256 | fast unit/determinism checks |
| `small` | 8 | 1024 | quick local figures |
| `medium` | 8 | 2048 | gated regime V&V (= T0-17 scale) |
| `big` | 16 | ~12 k | presentable cloud GPU figures |

> Note on the cloud run: full-coupled **bit-level determinism is asserted on
> CPU**; on GPU the variable-coefficient GMG's residual reduction uses a float
> atomic, so a same-config GPU double run may differ in the last bits (the
> *P2G coupling itself* is atomic-free and bit-reproducible — verified on
> GPU in T0-17). A deterministic (tree) GMG reduction is the follow-up if
> GPU bit-determinism is needed end-to-end.

Provenance: closures #28–#30 (Ergun 1952; Wen & Yu 1966; Gidaspow 1994;
Anderson & Jackson 1967; CIC mapping per Zhu et al. 2007; subcycling per
Tsuji et al. 1993). Background: `docs/showcase_feng.md` (case 2).
