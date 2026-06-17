"""Verify the 5 adversarial-review findings (codex_F0_kernel_review.md) are fixed."""
import numpy as np, warp as wp
import sys; sys.path.insert(0, r"C:\_Projects\SimTalks\fem")
from simtalks.solid import FemSolid
wp.init()

def reg_tet():
    nodes = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], float)
    return nodes, np.array([[0,1,2,3]], int)

ok = {}

# F1: stable_dt(0.9) must now be stable (true element eigenvalue bound)
nodes, elems = reg_tet()
fem = FemSolid(nodes, elems, E=1.0, nu=0.0, rho=1.0, device="cpu")
rng = np.random.RandomState(0)
fem.set_state(x=nodes + 1e-3*rng.randn(4,3))
dt = fem.stable_dt(0.9); e0 = fem.total_energy_sync(dt); emax=e0
for _ in range(400):
    fem.step(dt); e = fem.total_energy_sync(dt); emax=max(emax,abs(e))
ok["F1 stable_dt(0.9) bounded"] = np.isfinite(emax) and emax < 5*e0
print(f"F1: dt_crit={fem._dt_crit:.4e}, stable_dt(0.9)={dt:.4e}, emax/e0={emax/e0:.3f} finite={np.isfinite(emax)}")

# F2: BC state machine
nodes, elems = reg_tet()
fem = FemSolid(nodes, elems, E=1.0, nu=0.0, rho=1.0, device="cpu", fixed_nodes=[0])
fem.set_displacement(np.tile([0.2,0,0],(4,1)))   # fixed node 0 must NOT move
fixed_stays = np.allclose(fem.node_disp(0), 0.0)
try:
    fem.set_driven_velocity([0],[1,0,0]); drove_fixed=True   # should raise
except ValueError: drove_fixed=False
try:
    fem.set_driven_velocity([-1],[1,0,0]); neg_ok=True       # should raise
except ValueError: neg_ok=False
ok["F2 fixed clamped + driven guards"] = fixed_stays and (not drove_fixed) and (not neg_ok)
print(f"F2: fixed_stays={fixed_stays}, reject_drive_fixed={not drove_fixed}, reject_neg_idx={not neg_ok}")

# F3: large rigid translation pseudo-strain
E,nu=1e7,0.0; mu=E/2
for shift in (0.0,1e3,1e6):
    fem = FemSolid(nodes, elems, E=E, nu=nu, rho=1.0, device="cpu")
    fem.set_state(x=nodes+shift)        # pure rigid translation
    sig=np.max(np.abs(fem.element_stresses()))
    fint=np.max(np.linalg.norm(fem.internal_force(),axis=1))
    print(f"F3: shift={shift:.0e}  max|sigma|={sig:.3e}  max|f_int|={fint:.3e}")
    if shift==1e3: ok["F3 rigid shift=1e3 pseudo-stress small"]= sig < 1.0  # was 1.35e-2*E-scale; want tiny
# use a scale-relative check at 1e3
fem = FemSolid(nodes, elems, E=E, nu=nu, rho=1.0, device="cpu"); fem.set_state(x=nodes+1e3)
ok["F3 rigid shift=1e3 pseudo-stress small"] = np.max(np.abs(fem.element_stresses())) < 1e-2*E*1e-3  # << pre-fix

# F4: material validation
def raises(**kw):
    try: FemSolid(nodes,elems,device="cpu",**kw); return False
    except ValueError: return True
ok["F4 E<0 raises"]=raises(E=-1.0,nu=0.3,rho=1.0)
ok["F4 rho=0 raises"]=raises(E=1.0,nu=0.3,rho=0.0)
ok["F4 nu=0.5 raises"]=raises(E=1.0,nu=0.5,rho=1.0)
print(f"F4: E<0={ok['F4 E<0 raises']}, rho=0={ok['F4 rho=0 raises']}, nu=0.5={ok['F4 nu=0.5 raises']}")

# F5: degenerate element -> ValueError (not LinAlgError)
def deg_raises(badelems):
    try: FemSolid(nodes,badelems,E=1.0,nu=0.3,rho=1.0,device="cpu"); return "no-error"
    except ValueError: return "ValueError"
    except Exception as ex: return type(ex).__name__
dup = np.array([[0,1,2,2]],int)            # duplicate node -> coplanar/singular
copl= np.array([[0,1,2,0]],int)
ok["F5 duplicate->ValueError"]= deg_raises(dup)=="ValueError"
ok["F5 coplanar->ValueError"]= deg_raises(copl)=="ValueError"
print(f"F5: dup={deg_raises(dup)}, coplanar={deg_raises(copl)}")

print("\n=== review-fix verification ===")
for k,v in ok.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}")
print("ALL", "GREEN" if all(ok.values()) else "RED")
