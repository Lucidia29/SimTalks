'''Rocky DEM — angle of repose (dev-scale, CPU): BUILD step (see rocky/README.md).

This script ONLY builds + saves the project (repose_cpu.rocky); it does NOT run
the sim (StartSimulation is async under --script). 3-step headless flow:
  1) "...Rocky.exe" --headless --script <thisfile> --ncpus 6        (build + save)
  2) "...Rocky.exe" --headless --simulate repose_cpu.rocky --ncpus 6 (run to end)
  3) "...Rocky.exe" --headless --script export_rocky.py             (export xyz)

Same physics/materials as SimTalks (validation/angle_of_repose/SPEC.md):
damped-Hertzian normal + Mindlin-Deresiewicz tangential + rolling type_1;
PP e=0.1 mu=0.545 roll=0.01; PW e=0.2 mu=0.5 roll=0.01. Dev scale: r=6mm spheres,
shared STL geometry, packed grid (AddCustomInput) -> settle -> lift 0.75 m/s/0.4s.
'''
from __future__ import annotations
import argparse
import math
import os

parser = argparse.ArgumentParser()
parser.add_argument('--cpu', action='store_true')
parser.add_argument('--cores', type=int, default=6)
args, _ = parser.parse_known_args()

# --- paths ---
# Rocky's macro sandbox sets a bogus __file__ (inside its frozen library.zip), so
# __file__-relative paths resolve under Rocky's install. The framework adapter passes
# the real case dir via REPOSE_BASE; the hardcoded default is only for standalone runs
# on the dev machine. (Make it portable -> set REPOSE_BASE when running elsewhere.)
BASE = os.environ.get('REPOSE_BASE', r'C:\_Projects\SimTalks\validation\angle_of_repose')
GEOM = os.path.join(BASE, 'geometry')
# shared packed grid; REPOSE_PACKING lets a GPU large-scale run point at a big packing
PACKING = os.environ.get('REPOSE_PACKING', os.path.join(BASE, 'results', 'rocky', 'packing.csv'))
OUTDIR = os.environ.get('REPOSE_DIR', os.path.join(BASE, 'results', 'rocky'))
PROJECT = os.path.join(OUTDIR, 'repose_cpu.rocky')

# --- parameters (SPEC §2-4; dev r=6mm, full r=1mm via REPOSE_RADIUS) ---
R_P = float(os.environ.get('REPOSE_RADIUS', '0.006'))   # 0.006 dev, 0.001 GPU full
D_P = 2 * R_P
RHO_P, E_P, NU_P = 2678.0, 5.98e7, 0.3
RHO_W, E_W, NU_W = 7800.0, 1.82e11, 0.3
_MU_R = float(os.environ.get('REPOSE_MU_R', '0.01'))   # case 01=0.01, 01b=0.3, settling=0
PP_E, PP_MU, PP_ROLL = 0.10, 0.545, _MU_R
PW_E, PW_MU, PW_ROLL = 0.20, 0.50, _MU_R
# DT must shrink with radius (Rayleigh ~ r); set REPOSE_DT to match the SimTalks run.
DURATION, DT, OUT_INT = (float(os.environ.get('REPOSE_DURATION', '1.0')),
                         float(os.environ.get('REPOSE_DT', '1.5e-5')), 0.05)
LIFT_V, LIFT_START, LIFT_STOP = 0.75, 0.30, 0.70   # settle 0.3s, then lift 0.4s
_NO_LIFT = os.environ.get('REPOSE_NO_LIFT', '') not in ('', '0')   # Phase B: settle-only


def log(m):
    s = f'[rocky-repose] {m}'
    print(s, flush=True)
    try:                                  # Rocky redirects --script stdout; also log to file
        os.makedirs(OUTDIR, exist_ok=True)
        with open(os.path.join(OUTDIR, 'script.log'), 'a') as f:
            f.write(s + '\n')
    except Exception:
        pass


log(f'BASE={BASE}  mu_r={_MU_R}  cores={args.cores}  OUTDIR={OUTDIR}')
project = app.CreateProject()
study = project.GetStudy()
study.SetName('Angle of Repose CPU (SimTalks compare)')

# ImportWall needs a saved project (triggers an implicit save); project.SaveProject
# pops a GUI dialog (crashes headless). Last untested candidate: app-level save.
os.makedirs(OUTDIR, exist_ok=True)
app.SaveProject(PROJECT)
log('after app.SaveProject, filename=' + repr(project.GetProjectFilename()))

physics = study.GetPhysics()
physics.SetGravityStartTime(0.0, 's')
physics.SetGravityStopTime(DURATION, 's')
physics.SetGravityYDirection(0.0, 'm/s2')
physics.SetGravityZDirection(-9.81, 'm/s2')
def set_model(setter, *candidates):
    """Try model-name candidates until one is accepted. Rocky's model vocabulary
    differs by version (tangential is 'mindlin_deresiewicz' in rocky30 dev vs
    'linear_spring_coulomb_limit' in v251); log rejections (they list valid values)."""
    fn = getattr(physics, setter, None)
    if fn is None:
        log(f'{setter}: NOT available'); return
    for c in candidates:
        try:
            fn(c); log(f'{setter} = {c}'); return
        except Exception as e:
            log(f'{setter}({c!r}) rejected: {e}')
    log(f'{setter}: NO candidate accepted — left default')

# tangential 'mindlin_deresiewicz' = Hertz-Mindlin, matches SimTalks (clean compare)
set_model('SetNormalForceModel', 'damped_hertzian', 'hertzian', 'hertz_mindlin')
set_model('SetTangentialForceModel', 'mindlin_deresiewicz', 'coulomb_limit', 'elastic_coulomb')
set_model('SetRollingResistanceModel', 'type_1', 'type_c', 'constant_torque', 'type_a')
set_model('SetRestitutionModel', 'constant')

mats = study.GetMaterialCollection()
mp = mats.New(); mp.SetName('Particle Material'); mp.SetDensity(RHO_P, 'kg/m3')
mp.SetYoungsModulus(E_P, 'N/m2'); mp.SetPoissonRatio(NU_P)
mw = mats.New(); mw.SetName('Wall Material'); mw.SetDensity(RHO_W, 'kg/m3')
mw.SetYoungsModulus(E_W, 'N/m2'); mw.SetPoissonRatio(NU_W)

inter = study.GetMaterialsInteractionCollection()
pp = inter.GetMaterialsInteraction('Particle Material', 'Particle Material')
pp.SetRestitutionCoefficient(PP_E); pp.SetStaticFriction(PP_MU); pp.SetDynamicFriction(PP_MU)
if hasattr(pp, 'SetRollingResistance'):
    pp.SetRollingResistance(PP_ROLL)
pw = inter.GetMaterialsInteraction('Particle Material', 'Wall Material')
pw.SetRestitutionCoefficient(PW_E); pw.SetStaticFriction(PW_MU); pw.SetDynamicFriction(PW_MU)
if hasattr(pw, 'SetRollingResistance'):
    pw.SetRollingResistance(PW_ROLL)

particle = study.GetParticleCollection().New()
particle.SetName('SphericalParticle'); particle.SetShape('sphere')
particle.SetMaterial('Particle Material'); particle.SetRollingResistance(PP_ROLL)
particle.SetSizeType('equivalent_diameter')
dl = particle.GetSizeDistributionList()
de = dl[0] if len(dl) > 0 else dl.New()
de.SetSize(D_P, 'm'); de.SetCumulativePercentage(100)

log('importing shared STL geometry...')
plate = study.ImportWall(os.path.join(GEOM, 'geometry_plate.stl'))[0]
plate.SetName('BasePlate'); plate.SetMaterial('Wall Material')
cyl = study.ImportWall(os.path.join(GEOM, 'geometry_cylinder.stl'))[0]
cyl.SetName('Cylinder'); cyl.SetMaterial('Wall Material')

if not _NO_LIFT:
    log('cylinder lift motion...')
    mot = study.GetMotionFrameSource().NewFrame(); mot.SetName('Lift')
    mot.AddTranslationMotion(start_time=(LIFT_START, 's'), stop_time=(LIFT_STOP, 's'),
                             velocity=((0.0, 0.0, LIFT_V), 'm/s'))
    mot.ApplyTo(cyl)
else:
    log('settle-only (Phase B): no lift motion')

log(f'packed input from {PACKING}')
ci = study.GetParticleInputCollection().AddCustomInput()
ci.SetName('InitialPacking'); ci.SetParticle('SphericalParticle'); ci.SetFilePath(PACKING)

solver = study.GetSimulatorRun()
solver.SetSimulationDuration(DURATION, 's')
if hasattr(solver, 'SetUseFixedTimestep'):
    solver.SetUseFixedTimestep(True)
solver.SetFixedTimestep(DT, 's'); solver.SetTimeInterval(OUT_INT, 's')
solver.SetSimulationTarget(os.environ.get('REPOSE_TARGET', 'CPU').upper())   # CPU | GPU
if hasattr(solver, 'SetNumProcessors'):
    solver.SetNumProcessors(args.cores)
if hasattr(solver, 'SetSimulationPrecision'):
    solver.SetSimulationPrecision('double')

# re-save the FULLY-built project (the early save was before geometry/input were
# added) so `Rocky.exe --simulate <proj>.rocky` batch-runs the complete setup.
app.SaveProject(PROJECT)
log('build + save done; filename=' + repr(project.GetProjectFilename()))
