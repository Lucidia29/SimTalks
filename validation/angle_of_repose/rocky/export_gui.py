'''Headless export for a GUI-run Rocky project -> particles_final.npz + meta.json
for harness.py. Use this when the simulation was run in the Rocky GUI (which does
NOT auto-produce the npz the harness eats). Parameterized via env so the meta is
HONEST for your actual run (radius/dt/wall/precision), unlike export_rocky.py whose
meta is hardcoded to the dev case.

Run (PowerShell, one var per line; then call Rocky):
  $env:ROCKY_PROJECT = "D:\\path\\to\\your_project.rocky"
  $env:REPOSE_DIR    = "D:\\_Projects\\SimTalks\\validation\\angle_of_repose\\results\\full\\rocky"
  $env:REPOSE_RADIUS = "0.001"
  $env:REPOSE_DT     = "2e-6"
  $env:REPOSE_WALL   = "4711.7"     # elapsed_execution_time from the .out
  $env:REPOSE_SIMTIME= "1.0"
  $env:REPOSE_MU_R   = "0.3"
  & "C:\\Program Files\\ANSYS Inc\\v251\\rocky\\bin\\Rocky.exe" --headless `
    --script D:\\_Projects\\SimTalks\\validation\\angle_of_repose\\rocky\\export_gui.py
'''
import json
import os

PROJ = os.environ.get('ROCKY_PROJECT')           # REQUIRED: your .rocky project file
OUTDIR = os.environ.get('REPOSE_DIR', os.path.dirname(os.path.abspath(PROJ or '.')))
RADIUS = float(os.environ.get('REPOSE_RADIUS', '0.001'))
DT = float(os.environ.get('REPOSE_DT', '2e-6'))
WALL = float(os.environ.get('REPOSE_WALL', '0') or '0')
SIMTIME = float(os.environ.get('REPOSE_SIMTIME', '1.0'))
MU_R = float(os.environ.get('REPOSE_MU_R', '0.3'))
PRECISION = os.environ.get('REPOSE_PRECISION', 'fp32')   # Rocky GPU solver = single
DEVICE = os.environ.get('REPOSE_DEVICE', 'gpu')

os.makedirs(OUTDIR, exist_ok=True)


def log(m):
    s = '[rocky-gui-export] ' + str(m)
    print(s, flush=True)
    try:
        with open(os.path.join(OUTDIR, 'export.log'), 'a') as f:
            f.write(s + '\n')
    except Exception:
        pass


if not PROJ:
    raise RuntimeError('set $env:ROCKY_PROJECT to your .rocky project file first')
log(f'opening {PROJ}')

# 1) open the GUI-saved+simulated project (robust across Rocky API spellings)
proj = None
for m in ('OpenProject', 'LoadProject', 'Open'):
    fn = getattr(app, m, None)
    if fn is not None:
        try:
            r = fn(PROJ)
            proj = r if r is not None else getattr(app, 'GetProject', lambda: None)()
            log(f'opened via app.{m}() -> {type(proj).__name__}')
            break
        except Exception as e:
            log(f'app.{m}() failed: {type(e).__name__}: {e}')
if proj is None:
    for m in ('GetProject', 'GetCurrentProject', 'GetActiveProject'):
        if hasattr(app, m):
            try:
                proj = getattr(app, m)(); log(f'proj via app.{m}()'); break
            except Exception as e:
                log(f'app.{m}() failed: {e}')

study = proj.GetStudy() if proj is not None and hasattr(proj, 'GetStudy') else None
if study is None:
    raise RuntimeError('NO_STUDY app_methods=' + repr([n for n in dir(app) if not n.startswith('_')]))

# 2) final particle centroids (RAParticles = one cell per particle; cell center = position)
import numpy as np
particles = study.GetParticles()
ts = particles.GetTimeSet()
times = list(ts) if hasattr(ts, '__iter__') else ts
n_times = len(times)
log(f'n_times={n_times}')

tstep = None
for cand in (times[-1], n_times - 1):     # TimeStep object first, then index fallback
    try:
        npart = particles.GetNumberOfParticles(cand)
        tstep = cand; log(f'GetNumberOfParticles={npart} via {type(cand).__name__}'); break
    except Exception as e:
        log(f'GetNumberOfParticles({type(cand).__name__}) failed: {e}')
if tstep is None:
    raise RuntimeError('cannot determine time_step arg form')

xyz = np.asarray(particles.GetCellCenterAsArray(tstep), float)
try:
    act = np.asarray(particles.GetActivesArray(tstep)).astype(bool)
    if act.size == xyz.shape[0]:
        xyz = xyz[act]
except Exception as e:
    log(f'GetActivesArray failed (keeping all): {e}')
xyz = xyz.reshape(-1, 3)

np.savez_compressed(os.path.join(OUTDIR, 'particles_final.npz'), xyz=xyz)
meta = {'code': 'rocky', 'n_particles': int(xyz.shape[0]),
        'n_steps': int(round(SIMTIME / DT)), 'dt': DT, 'sim_time': SIMTIME,
        'wall_clock_s': WALL, 'device': DEVICE, 'precision': PRECISION, 'mu_r': MU_R,
        'mode': 'repose', 'rolling': 'type_a',
        'particle_radius': RADIUS, 'particle_diameter': 2 * RADIUS,
        'note': 'Rocky v251 GPU (single precision); GUI run; packed grid + '
                'settle 0.3s + lift 0.75m/s 0.3-0.7s + settle; Type A rolling'}
with open(os.path.join(OUTDIR, 'meta.json'), 'w') as f:
    json.dump(meta, f, indent=2)
log(f'EXPORT OK -> particles_final.npz  n={xyz.shape[0]}  '
    f'(z {xyz[:, 2].min():.3f}..{xyz[:, 2].max():.3f} m)  '
    f'p-steps/s={xyz.shape[0] * (SIMTIME/DT) / WALL:.3e}' if WALL > 0 else 'EXPORT OK')
