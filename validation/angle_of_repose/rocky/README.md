# Rocky side — angle of repose (headless, for SimTalks comparison)

Drives **Rocky** (ANSYS Rocky / rocky30) fully headless via `Rocky.exe`, so a
SimTalks-vs-Rocky benchmark can run with no GUI. Result data stays out of git
(`validation/**/results/` is gitignored); these scripts are clean-room scaffolding
that only use Rocky's public scripting API.

## 3-step workflow

```bash
ROCKY="C:/Program Files/ANSYS Inc/v251/rocky/bin/Rocky.exe"
RES=validation/angle_of_repose/results/rocky

# 0) generate the packed input (jittered grid of spheres in the cylinder)
python validation/angle_of_repose/rocky/gen_packing.py --radius 0.006

# 1) BUILD + SAVE the project (no sim) -> repose_cpu.rocky
"$ROCKY" --headless --script validation/angle_of_repose/rocky/rocky_repose_cpu.py \
         --ncpus 6 --redirect-error $RES/build_err.log

# 2) SIMULATE the saved project to completion (batch)
"$ROCKY" --headless --simulate $RES/repose_cpu.rocky --ncpus 6 --redirect-error $RES/sim_err.log

# 3) EXPORT final particle centroids -> particles_final.npz (+ meta.json)
"$ROCKY" --headless --script validation/angle_of_repose/rocky/export_rocky.py \
         --redirect-error $RES/export_err.log

# then: python validation/angle_of_repose/harness.py --codes simtalks rocky
```

## Gotchas discovered (rocky30 / v251 headless)

- **`__file__` is bogus** in Rocky's macro sandbox (points inside `library.zip`),
  so `__file__`-relative paths resolve under the Rocky install. **Hardcode** the
  case dir (`BASE`).
- **`project.SaveProject(path)` pops a GUI Save-As dialog** (`AskSaveFilename`),
  which returns `None` headless and crashes inside Qt (uncatchable). Use
  **`app.SaveProject(path)`** instead — it saves to the path with no dialog.
  `ImportWall` triggers an implicit save, so the project must be saved *before*
  importing geometry.
- **`StartSimulation()` is async** under `--script`; the script returns and Rocky
  aborts the sim. Don't run the sim from the build script — save the `.rocky` and
  run it with **`--simulate <proj>.rocky`** (batch, runs to completion).
- **Model-name vocabulary differs by version**: tangential is
  `mindlin_deresiewicz` in rocky30 (it was `linear_spring_coulomb_limit` in some
  v251 builds). `set_model()` tries candidates and logs rejections.
- **Export**: there is no particle-position export on the export toolkit (that's
  forces/loads/STL). Positions are particle *cell centers*:
  `study.GetParticles().GetCellCenterAsArray(timeStep)` where `timeStep` is a
  `TimeStep` **object** from `GetTimeSet()[-1]` (not an index).
- `print()`/file logging is unreliable in the sandbox unless `BASE` is correct;
  use `--redirect-error <file>` to see tracebacks. `script.log` works once paths
  are right.
