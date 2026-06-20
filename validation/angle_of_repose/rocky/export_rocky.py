'''Post-sim export: open the simulated repose_cpu.rocky, pull final particle
positions, write results/rocky/particles_final.npz (+ meta.json) for harness.py.

Run headless after --simulate:
  "...Rocky.exe" --headless --script export_rocky.py
(file/print logging is unreliable in Rocky's sandbox; we also write export.log and,
 on failure, RAISE the discovered API so it reaches --redirect-error.)
'''
import json
import os

BASE = r'C:\_Projects\SimTalks\validation\angle_of_repose'
OUTDIR = os.environ.get('REPOSE_DIR', os.path.join(BASE, 'results', 'rocky'))
PROJ = os.path.join(OUTDIR, 'repose_cpu.rocky')


def log(m):
    s = '[rocky-export] ' + str(m)
    print(s, flush=True)
    try:
        with open(os.path.join(OUTDIR, 'export.log'), 'a') as f:
            f.write(s + '\n')
    except Exception:
        pass


# 1) open the saved+simulated project
log('app open methods: ' + repr([n for n in dir(app)
                                 if any(k in n.lower() for k in ('open', 'load', 'project'))]))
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

# 2) export final particle centroids (RAParticles models each particle as a cell;
#    cell centers == particle positions at the current timestep).
import numpy as np
particles = study.GetParticles()
# getters take a time_step argument (index into the time set); use the last step.
ts = particles.GetTimeSet()
times = list(ts) if hasattr(ts, '__iter__') else ts
n_times = len(times)
log(f'n_times={n_times}  last_type={type(times[-1]).__name__}  '
    f'curves={[str(c) for c in particles.GetCurveNames()]}')

tstep = None
for cand in (times[-1], n_times - 1):     # TimeStep object first, then index fallback
    try:
        npart = particles.GetNumberOfParticles(cand)
        tstep = cand; log(f'GetNumberOfParticles(ok)={npart} via {type(cand).__name__}'); break
    except Exception as e:
        log(f'GetNumberOfParticles({type(cand).__name__}) failed: {e}')
if tstep is None:
    raise RuntimeError('cannot determine time_step arg form')

xyz = np.asarray(particles.GetCellCenterAsArray(tstep), float)
try:
    act = np.asarray(particles.GetActivesArray(tstep)).astype(bool)
except Exception as e:
    act = None
    log(f'GetActivesArray failed: {e}')
log(f'xyz.shape={xyz.shape} actives={None if act is None else (act.shape, int(act.sum()))}')
if act is not None and act.size == xyz.shape[0]:
    xyz = xyz[act]
xyz = xyz.reshape(-1, 3)

np.savez_compressed(os.path.join(OUTDIR, 'particles_final.npz'), xyz=xyz)
meta = {'code': 'rocky', 'n_particles': int(xyz.shape[0]),
        'n_steps': int(round(1.0 / 1.5e-5)), 'dt': 1.5e-5, 'sim_time': 1.0,
        'wall_clock_s': 62.0, 'device': 'cpu', 'precision': 'double',
        'particle_radius': 0.006, 'particle_diameter': 0.012,
        'note': 'Rocky v251/rocky30, CPU x6; packed grid + settle + lift 0.75m/s/0.4s'}
with open(os.path.join(OUTDIR, 'meta.json'), 'w') as f:
    json.dump(meta, f, indent=2)
log(f'EXPORT OK -> particles_final.npz  n={xyz.shape[0]}  (z range '
    f'{xyz[:, 2].min():.3f}..{xyz[:, 2].max():.3f} m)')
