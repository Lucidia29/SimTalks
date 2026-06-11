"""Declarative scene schema — the agent-facing description of a simulation.

Design goals (agent-native):
  - a Scene is a single validated JSON/dict: everything needed to reproduce
    a run, nothing imperative;
  - machine-discoverable: `Scene.model_json_schema()` exports a JSON Schema
    that an LLM agent can read to learn the full input space;
  - every field has units in SI and a description;
  - validation errors are precise and field-addressed (pydantic), so an agent
    can self-correct.

Execution lives in demcore.runner (Scene -> DemSim -> frames + report).
"""

from typing import List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, Field, model_validator

Vec3 = Tuple[float, float, float]


class Material(BaseModel):
    """Bulk + contact material. Used by particles, walls and meshes."""
    name: str
    density: float = Field(..., gt=0, description="kg/m^3")
    # linear-model contact parameters
    kn: Optional[float] = Field(None, gt=0, description="normal stiffness N/m")
    cn: Optional[float] = Field(None, ge=0, description="normal damping N*s/m")
    kt: Optional[float] = Field(None, gt=0, description="tangential stiffness N/m (default 2/7 kn)")
    ct: Optional[float] = Field(None, ge=0, description="tangential damping N*s/m")
    # hertz-model parameters
    young: Optional[float] = Field(None, gt=0, description="Young's modulus Pa")
    poisson: float = Field(0.3, ge=0, lt=0.5)
    restitution: Optional[float] = Field(None, gt=0, le=1.0,
                                         description="sets Hertz damping beta")
    # friction
    friction: float = Field(0.0, ge=0, description="sliding friction mu_s")
    rolling_friction: float = Field(0.0, ge=0, description="EPSD mu_r")


class ContactModel(BaseModel):
    type: Literal["linear", "hertz"] = "linear"


class Domain(BaseModel):
    """Axis-aligned simulation box. Periodic axes have no walls (v1 wrap-only:
    no cross-boundary contact). Open faces delete exiting particles
    (EDEM-style outflow; removals are counted in the run report)."""
    lo: Vec3 = Field(..., description="m")
    hi: Vec3 = Field(..., description="m")
    periodic: Tuple[bool, bool, bool] = (False, False, False)
    open_faces: Tuple[bool, bool, bool, bool, bool, bool] = Field(
        (True,) * 6,
        description="outflow faces (DEFAULT all open: leaving the domain "
                    "deletes the particle, EDEM-style). Set false per face "
                    "for solid walls; order: x-lo, x-hi, y-lo, y-hi, z-lo, z-hi")
    wall_material: str = Field(..., description="material name for box walls")

    @model_validator(mode="after")
    def _check_box(self):
        if not all(h > l for l, h in zip(self.lo, self.hi)):
            raise ValueError("domain hi must exceed lo on every axis")
        for ax in range(3):
            if self.periodic[ax] and (self.open_faces[2 * ax]
                                      or self.open_faces[2 * ax + 1]):
                raise ValueError("an axis cannot be both periodic and open")
        return self


class MeshBoundary(BaseModel):
    """Triangle-mesh boundary loaded from STL, with optional rigid motion."""
    stl_path: str
    material: str
    translate: Vec3 = Field((0.0, 0.0, 0.0),
                            description="m; applied to vertices after load")
    velocity: Vec3 = (0.0, 0.0, 0.0)
    omega: Vec3 = Field((0.0, 0.0, 0.0), description="rad/s, about pivot")
    pivot: Vec3 = (0.0, 0.0, 0.0)


class ExplicitParticles(BaseModel):
    """Explicit positions (small scenes / tests)."""
    kind: Literal["explicit"] = "explicit"
    material: str
    radius: float = Field(..., gt=0, description="m")
    positions: List[Vec3]
    velocities: Optional[List[Vec3]] = None

    @model_validator(mode="after")
    def _check_velocity_count(self):
        if self.velocities is not None and len(self.velocities) != len(self.positions):
            raise ValueError("explicit velocities length must equal positions length")
        return self


class PackedBed(BaseModel):
    """Volume packing by radius growth to jamming (see generate.pack_box)."""
    kind: Literal["packed_bed"] = "packed_bed"
    material: str
    count: int = Field(..., gt=0)
    region_lo: Vec3
    region_hi: Vec3
    target_phi: float = Field(0.64, gt=0.3, lt=0.74)
    seed: int = 0

    @model_validator(mode="after")
    def _check_region(self):
        if not all(h > l for l, h in zip(self.region_lo, self.region_hi)):
            raise ValueError("packed_bed region_hi must exceed region_lo on every axis")
        return self


class PourInjector(BaseModel):
    """Disk-source injector (generate.DiskInjector); overlap-free birth."""
    kind: Literal["injector"] = "injector"
    material: str
    radius: float = Field(..., gt=0, description="particle radius m")
    count: int = Field(..., gt=0, description="total particles to inject")
    center: Vec3
    disk_radius: float = Field(..., gt=0, description="m")
    direction: Vec3 = (0.0, -1.0, 0.0)
    speed: float = Field(1.0, gt=0, description="m/s")
    rate: float = Field(..., gt=0, description="particles/s")
    seed: int = 0

    @model_validator(mode="after")
    def _check_disk_capacity(self):
        if self.disk_radius < 2.5 * self.radius:
            raise ValueError("injector disk_radius must be at least 2.5 * radius")
        return self


ParticleSource = Union[ExplicitParticles, PackedBed, PourInjector]


class Bonds(BaseModel):
    """Parallel-bond (BPM) network created between neighbours at t=0."""
    kn: float = Field(..., gt=0, description="bond normal stiffness Pa/m")
    ks: Optional[float] = Field(None, gt=0, description="default 0.4 kn")
    sigma_c: float = Field(1e30, gt=0, description="tensile strength Pa")
    tau_c: float = Field(1e30, gt=0, description="shear strength Pa")
    radius_factor: float = Field(1.0, gt=0, le=1.0)
    gap_factor: float = Field(0.05, ge=0, description="bond if gap < f*(ri+rj)")


class Output(BaseModel):
    directory: str = "out"
    frame_interval: float = Field(0.0, ge=0, description="s; 0 = no frames")
    formats: List[Literal["vtp", "h5"]] = ["vtp"]


class Solver(BaseModel):
    duration: float = Field(..., gt=0, description="physical time s")
    dt: Union[float, Literal["auto"]] = Field(
        "auto", description="step s, or 'auto' (stable_timestep, safety 0.2)")
    gravity: Vec3 = (0.0, -9.81, 0.0)
    global_damping: float = Field(0.0, ge=0, description="1/s; quasi-statics only")
    device: Optional[str] = Field(None, description="'cpu' / 'cuda' / None=auto")


class Scene(BaseModel):
    """Complete declarative simulation description (demcore scene v0.1)."""
    schema_version: Literal["0.1"] = "0.1"
    description: str = ""
    contact_model: ContactModel = ContactModel()
    materials: List[Material]
    domain: Domain
    mesh_boundaries: List[MeshBoundary] = []
    particles: List[ParticleSource]
    bonds: Optional[Bonds] = None
    solver: Solver
    output: Output = Output()

    @model_validator(mode="after")
    def _check_refs(self):
        names = {m.name for m in self.materials}
        if len(names) != len(self.materials):
            raise ValueError("duplicate material names")
        refs = [self.domain.wall_material]
        refs += [b.material for b in self.mesh_boundaries]
        refs += [p.material for p in self.particles]
        for r in refs:
            if r not in names:
                raise ValueError(f"unknown material reference: '{r}'")
        if self.contact_model.type == "linear":
            for m in self.materials:
                if m.kn is None:
                    raise ValueError(f"material '{m.name}': linear model needs kn")
        else:
            for m in self.materials:
                if m.young is None:
                    raise ValueError(f"material '{m.name}': hertz model needs young")
        for p in self.particles:
            if p.kind == "packed_bed":
                inside_lo = all(v >= lo for v, lo in zip(p.region_lo, self.domain.lo))
                inside_hi = all(v <= hi for v, hi in zip(p.region_hi, self.domain.hi))
                if not (inside_lo and inside_hi):
                    raise ValueError("packed_bed region must lie within domain")
        return self


def json_schema() -> dict:
    """JSON Schema of Scene — give this to an agent to learn the input space."""
    return Scene.model_json_schema()
