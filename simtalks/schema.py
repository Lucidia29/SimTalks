"""Declarative scene schema — the agent-facing description of a simulation.

Design goals (agent-native):
  - a Scene is a single validated JSON/dict: everything needed to reproduce
    a run, nothing imperative;
  - machine-discoverable: `Scene.model_json_schema()` exports a JSON Schema
    that an LLM agent can read to learn the full input space;
  - every field has units in SI and a description;
  - validation errors are precise and field-addressed (pydantic), so an agent
    can self-correct.

Execution lives in simtalks.forward (Scene -> DEMSolver -> frames + report).
"""

import math

from typing import Annotated, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .particle.psd import truncation_bounds

Vec3 = Tuple[float, float, float]
Vec4 = Tuple[float, float, float, float]
PositiveFloat = Annotated[float, Field(gt=0)]
SizeBasis = Literal["number", "mass", "volume"]
SIZE_BASIS_DESCRIPTION = (
    "PSD basis. Default 'number' samples the number distribution directly; "
    "'mass'/'volume' sample from g(r)/r^3 so the r^3-weighted output "
    "distribution follows the spec.")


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
    type: Literal["linear", "hertz", "hertz_md"] = Field(
        "linear",
        description=(
            "Contact model. 'hertz_md' is Hertz normal contact plus "
            "Mindlin-Deresiewicz partial-slip tangential history; it reduces "
            "near-normal oblique-impact tangential restitution overprediction. "
            "Opt-in only; default remains 'linear'."
        ),
    )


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


class FixedSize(BaseModel):
    """Monodisperse: every particle has the same radius."""
    type: Literal["fixed"] = "fixed"
    radius: float = Field(..., gt=0, description="m")


class UniformSize(BaseModel):
    """Uniform number-based size distribution on [r_min, r_max]."""
    type: Literal["uniform"] = "uniform"
    r_min: float = Field(..., gt=0, description="m")
    r_max: float = Field(..., gt=0, description="m")
    basis: SizeBasis = Field("number", description=SIZE_BASIS_DESCRIPTION)

    @model_validator(mode="after")
    def _check_bounds(self):
        if self.r_max <= self.r_min:
            raise ValueError("uniform size: r_max must exceed r_min")
        return self


class NormalSize(BaseModel):
    """Normal (Gaussian) number-based size distribution, truncated to
    [r_min, r_max] by rejection sampling (defaults mean +- 3*std)."""
    type: Literal["normal"] = "normal"
    mean: float = Field(..., gt=0, description="m")
    std: float = Field(..., gt=0, description="m")
    r_min: Optional[float] = Field(None, gt=0,
                                   description="m; default mean - 3*std")
    r_max: Optional[float] = Field(None, gt=0,
                                   description="m; default mean + 3*std")
    basis: SizeBasis = Field("number", description=SIZE_BASIS_DESCRIPTION)

    @model_validator(mode="after")
    def _check_bounds(self):
        lo, hi = truncation_bounds(self)
        if lo <= 0:
            raise ValueError("normal size: mean - 3*std <= 0 — radii could be"
                             " non-physical; give an explicit r_min > 0")
        if hi <= lo:
            raise ValueError("normal size: r_max must exceed r_min")
        return self


class LognormalSize(BaseModel):
    """Lognormal number-based size distribution: ln r ~ N(ln median,
    ln sigma_g), truncated to [r_min, r_max] (defaults median/sigma_g^3 ..
    median*sigma_g^3). The usual powder PSD."""
    type: Literal["lognormal"] = "lognormal"
    median: float = Field(..., gt=0, description="m; number-median radius")
    sigma_g: float = Field(..., gt=1,
                           description="geometric standard deviation (>1)")
    r_min: Optional[float] = Field(None, gt=0,
                                   description="m; default median/sigma_g^3")
    r_max: Optional[float] = Field(None, gt=0,
                                   description="m; default median*sigma_g^3")
    basis: SizeBasis = Field("number", description=SIZE_BASIS_DESCRIPTION)

    @model_validator(mode="after")
    def _check_bounds(self):
        lo, hi = truncation_bounds(self)
        if hi <= lo:
            raise ValueError("lognormal size: r_max must exceed r_min")
        return self


SizeDistribution = Annotated[
    Union[FixedSize, UniformSize, NormalSize, LognormalSize],
    Field(discriminator="type")]


class ExplicitParticles(BaseModel):
    """Explicit positions (small scenes / tests)."""
    # exactly-one-of radius/radii, machine-visible in the exported JSON
    # Schema (the model_validator below stays authoritative)
    model_config = ConfigDict(json_schema_extra={"oneOf": [
        {"properties": {"radius": {"type": "number"}}, "required": ["radius"]},
        {"properties": {"radii": {"type": "array"}}, "required": ["radii"]},
    ]})
    kind: Literal["explicit"] = "explicit"
    material: str
    radius: Optional[float] = Field(None, gt=0,
                                    description="m; same radius for all")
    radii: Optional[List[float]] = Field(
        None, description="m; per-particle radii (alternative to radius)")
    positions: List[Vec3]
    velocities: Optional[List[Vec3]] = None

    @model_validator(mode="after")
    def _check_arrays(self):
        if (self.radius is None) == (self.radii is None):
            raise ValueError("explicit particles need exactly one of "
                             "radius / radii")
        if self.radii is not None:
            if len(self.radii) != len(self.positions):
                raise ValueError("explicit radii length must equal positions length")
            if any(r <= 0 for r in self.radii):
                raise ValueError("explicit radii must all be positive")
        if self.velocities is not None and len(self.velocities) != len(self.positions):
            raise ValueError("explicit velocities length must equal positions length")
        return self


class PackedBed(BaseModel):
    """Volume packing by radius growth (see generate.pack_box / pack_poly).

    Without `size`: monodisperse, the radius is an OUTPUT of jamming at
    target_phi (default 0.64, applied by the runner). With `size`: radii are
    sampled from the distribution and honored exactly (scale growth to s=1);
    phi then follows from count and sampled radii, so target_phi must not be
    set — packing fails loudly if the demanded solid fraction is not
    reachable."""
    # target_phi/size mutual exclusion, machine-visible in the JSON Schema
    model_config = ConfigDict(json_schema_extra={"not": {"allOf": [
        {"properties": {"target_phi": {"type": "number"}},
         "required": ["target_phi"]},
        {"properties": {"size": {"type": "object"}}, "required": ["size"]},
    ]}})
    kind: Literal["packed_bed"] = "packed_bed"
    material: str
    count: int = Field(..., gt=0)
    region_lo: Vec3
    region_hi: Vec3
    target_phi: Optional[float] = Field(None, gt=0.3, lt=0.74,
                                        description="monodisperse only; "
                                                    "default 0.64")
    size: Optional[SizeDistribution] = None
    seed: int = 0

    @model_validator(mode="after")
    def _check_region(self):
        if not all(h > l for l, h in zip(self.region_lo, self.region_hi)):
            raise ValueError("packed_bed region_hi must exceed region_lo on every axis")
        # value-based, not model_fields_set: model_dump() round-trips must
        # stay valid (dump emits every field, including defaults)
        if self.size is not None and self.target_phi is not None:
            raise ValueError("packed_bed: target_phi cannot be combined with "
                             "size (phi follows from count and sampled radii)")
        return self


class PourInjector(BaseModel):
    """Disk-source factory (generate.DiskInjector); overlap-free birth.
    Particle sizes: either a single `radius` or a `size` distribution
    (sampled per particle at build time, reproducible via seed).
    Generation: exactly one of `rate` (particles/s) or `mass_rate` (kg/s);
    the factory is open on [start_time, end_time]. With `recycle`, this
    source's own particles deleted through open domain faces are re-emitted
    — `count` then bounds CONCURRENT particles from this source, not total
    throughput (steady-state conveying)."""
    # exactly-one-of constraints, machine-visible in the JSON Schema
    model_config = ConfigDict(json_schema_extra={"allOf": [
        {"oneOf": [
            {"properties": {"radius": {"type": "number"}},
             "required": ["radius"]},
            {"properties": {"size": {"type": "object"}},
             "required": ["size"]},
        ]},
        {"oneOf": [
            {"properties": {"rate": {"type": "number"}},
             "required": ["rate"]},
            {"properties": {"mass_rate": {"type": "number"}},
             "required": ["mass_rate"]},
        ]},
    ]})
    kind: Literal["injector"] = "injector"
    material: str
    radius: Optional[float] = Field(None, gt=0,
                                    description="particle radius m "
                                                "(alternative to size)")
    size: Optional[SizeDistribution] = None
    count: int = Field(..., gt=0,
                       description="pool size: total particles to inject, "
                                   "or max concurrent when recycle=true")
    center: Vec3
    disk_radius: float = Field(..., gt=0, description="m")
    direction: Vec3 = (0.0, -1.0, 0.0)
    speed: float = Field(1.0, gt=0, description="m/s")
    rate: Optional[float] = Field(None, gt=0,
                                  description="particles/s "
                                              "(alternative to mass_rate)")
    mass_rate: Optional[float] = Field(None, gt=0,
                                       description="kg/s (alternative to "
                                                   "rate)")
    start_time: float = Field(0.0, ge=0, description="s; factory opens")
    end_time: Optional[float] = Field(None, gt=0,
                                      description="s; factory closes "
                                                  "(default: never)")
    recycle: bool = Field(False,
                          description="re-emit own particles deleted "
                                      "through open faces")
    seed: int = 0

    @model_validator(mode="after")
    def _check_injector(self):
        if (self.radius is None) == (self.size is None):
            raise ValueError("injector needs exactly one of radius / size")
        if (self.rate is None) == (self.mass_rate is None):
            raise ValueError("injector needs exactly one of rate / mass_rate")
        if self.end_time is not None and self.end_time <= self.start_time:
            raise ValueError("injector end_time must exceed start_time")
        r_hi = (self.radius if self.radius is not None
                else truncation_bounds(self.size)[1])
        if self.disk_radius < 2.5 * r_hi:
            raise ValueError("injector disk_radius must be at least 2.5 * "
                             "the largest particle radius")
        return self


class BuiltinClumpTemplate(BaseModel):
    """Named multi-sphere clump template from built-in shape factories."""
    name: str = Field(..., description="unique clump template name")
    shape: Literal["dumbbell", "linear", "triangle", "tetrahedron"]
    radius: PositiveFloat = Field(..., description="m; member sphere radius")
    separation: Optional[PositiveFloat] = Field(
        None, description="m; dumbbell center distance")
    n: Optional[int] = Field(None, gt=1,
                             description="linear shape member count")
    overlap: Optional[float] = Field(
        None, ge=0.0, lt=1.0,
        description="linear shape neighbour overlap fraction")

    @model_validator(mode="after")
    def _check_shape_args(self):
        if self.shape == "dumbbell":
            if self.n is not None or self.overlap is not None:
                raise ValueError("dumbbell clump template only accepts separation")
        elif self.shape == "linear":
            if self.n is None:
                raise ValueError("linear clump template needs n")
            if self.separation is not None:
                raise ValueError("linear clump template does not accept separation")
        else:
            if (self.separation is not None or self.n is not None
                    or self.overlap is not None):
                raise ValueError(
                    f"{self.shape} clump template does not accept "
                    "separation, n or overlap")
        return self


class ExplicitClumpTemplate(BaseModel):
    """Named multi-sphere clump template from explicit member geometry."""
    name: str = Field(..., description="unique clump template name")
    shape: Literal["explicit"]
    offsets: List[Vec3] = Field(
        ..., min_length=1,
        description="m; member sphere centers in the template body frame")
    radii: List[PositiveFloat] = Field(
        ..., min_length=1, description="m; member sphere radii")

    @model_validator(mode="after")
    def _check_arrays(self):
        if len(self.offsets) != len(self.radii):
            raise ValueError("explicit clump offsets length must equal radii length")
        return self


ClumpTemplateSpec = Annotated[
    Union[BuiltinClumpTemplate, ExplicitClumpTemplate],
    Field(discriminator="shape")]


class ClumpParticles(BaseModel):
    """Particle source made of rigid multi-sphere clump copies."""
    kind: Literal["clump"] = "clump"
    template: str = Field(..., description="clump template name")
    material: str
    positions: List[Vec3] = Field(
        ..., min_length=1, description="m; clump COM world positions")
    orientations: Optional[Union[Literal["random"], List[Vec4]]] = Field(
        None, description="'random' or per-clump quaternion (x,y,z,w)")
    seed: Optional[int] = Field(
        None, description="random seed for random orientations")

    @model_validator(mode="after")
    def _check_arrays(self):
        if self.orientations is not None and not isinstance(self.orientations, str):
            if len(self.orientations) != len(self.positions):
                raise ValueError("clump orientations length must equal positions length")
        return self


ParticleSource = Annotated[
    Union[ExplicitParticles, PackedBed, PourInjector, ClumpParticles],
    Field(discriminator="kind")]


class Bonds(BaseModel):
    """Parallel-bond (BPM) network created between neighbours at t=0."""
    kn: float = Field(..., gt=0, description="bond normal stiffness Pa/m")
    ks: Optional[float] = Field(None, gt=0, description="default 0.4 kn")
    sigma_c: float = Field(1e30, gt=0, description="tensile strength Pa")
    tau_c: float = Field(1e30, gt=0, description="shear strength Pa")
    radius_factor: float = Field(1.0, gt=0, le=1.0)
    gap_factor: float = Field(0.05, ge=0, description="bond if gap < f*(ri+rj)")


class LiquidBridge(BaseModel):
    """Global pendular liquid bridge wetting every particle-particle pair."""
    surface_tension: float = Field(..., gt=0, description="液体表面张力 N/m")
    volume: float = Field(..., gt=0, description="每个液桥体积 m^3")
    contact_angle: float = Field(
        0.0, ge=0, lt=math.pi / 2, description="接触角 rad")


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
    """Complete declarative simulation description (simtalks scene v0.1)."""
    schema_version: Literal["0.1"] = "0.1"
    description: str = ""
    contact_model: ContactModel = ContactModel()
    materials: List[Material]
    domain: Domain
    mesh_boundaries: List[MeshBoundary] = []
    clump_templates: List[ClumpTemplateSpec] = []
    particles: List[ParticleSource]
    bonds: Optional[Bonds] = None
    liquid_bridge: Optional[LiquidBridge] = None
    solver: Solver
    output: Output = Output()

    @model_validator(mode="after")
    def _check_refs(self):
        names = {m.name for m in self.materials}
        if len(names) != len(self.materials):
            raise ValueError("duplicate material names")
        template_names = {t.name for t in self.clump_templates}
        if len(template_names) != len(self.clump_templates):
            raise ValueError("duplicate clump template names")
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
            elif p.kind == "injector":
                # conservative ball bound: every spawn point lies within
                # disk_radius of center, plus one particle radius. A disk
                # outside an open face would spawn-then-instantly-delete
                r_hi = (p.radius if p.radius is not None
                        else truncation_bounds(p.size)[1])
                reach = p.disk_radius + r_hi
                inside = all(c - reach >= lo and c + reach <= hi
                             for c, lo, hi in zip(p.center, self.domain.lo,
                                                  self.domain.hi))
                if not inside:
                    raise ValueError(
                        "injector disk (center +- disk_radius + max particle "
                        "radius) must lie inside the domain — spawning at or "
                        "beyond an open face deletes particles at birth")
            elif p.kind == "clump":
                if p.template not in template_names:
                    raise ValueError(
                        f"unknown clump template reference: '{p.template}'")
        return self


def json_schema() -> dict:
    """JSON Schema of Scene — give this to an agent to learn the input space."""
    return Scene.model_json_schema()
