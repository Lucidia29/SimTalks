"""Solver ABI — the capability-layered contract every solver provider exposes.

Repack R5b-0 (2026-06-16): **foundation only** — typed/versioned capability models
+ structural Protocols. Nothing here changes behavior; no solver implements these
yet. Adoption is incremental (R5b-1.., see docs/R5b_SOLVER_ABI_DESIGN.md).

The orchestrator (forward/inverse/coupling) and agents dispatch on ``capabilities()``
(machine-readable), **not** on isinstance.

Design stances (Codex-reviewed, R5b-0 hardened):
  * ``capabilities()`` returns a *versioned, typed* model, never a bare dict;
    models are ``extra="forbid"`` so a typo'd claim fails loud, and the two most
    safety-critical claims (``state_access``, ``deterministic``) are **required**
    (no optimistic defaults — GPU DEM is non-deterministic, for instance).
  * coupling fields split **extensivity** (what the quantity is) from
    **transfer_policy** (how to move it across non-matching discretisations).
  * differentiability is **not** a solver method — a native ``step()`` is generally
    not a differentiable tape; it is a separate ``GradientProvider``.
  * the existing ``Coupler`` keeps its nominal class + runtime guards; this module
    only *describes* coupling fields as metadata, it does not replace execution.
"""
from __future__ import annotations

from typing import Literal, Optional, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

ABI_VERSION = "0.1"

StateAccess = Literal["full", "restart", "observable", "none"]
DiffMode = Literal["none", "native_adjoint", "surrogate"]
Direction = Literal["read", "write", "bidir"]
Extensivity = Literal["intensive", "extensive", "density", "flux"]
TransferPolicy = Literal["conservative", "interpolate", "sample"]
Measure = Literal["point", "length", "area", "volume", "mass", "count"]


class _ABIModel(BaseModel):
    model_config = ConfigDict(extra="forbid")   # typo'd claim fails loud


class FieldSpec(_ABIModel):
    """One coupling field a solver reads/writes at its interface (declaration only).

    Carries the metadata a conservative cross-discretisation transfer needs.
    ``extensivity`` says *what the quantity is* (intensive temperature vs extensive
    force vs a flux); ``transfer_policy`` says *how to move it* across non-matching
    meshes (conservative integral vs interpolation vs point sample).
    """
    name: str
    location: str                       # node | face | cell | particle
    quantity: str                       # displacement | force | traction | heat_flux | temperature | source | ...
    unit: str
    frame: str = "global"
    direction: Direction = "read"
    shape: tuple[int, ...] = ()
    dtype: str = "float32"
    time_tag: str = "t_{n+1}"           # t_n | t_{n+1} | midpoint
    extensivity: Extensivity = "intensive"
    transfer_policy: TransferPolicy = "interpolate"
    measure: Optional[Measure] = None   # geometric measure the quantity is per/over
    sign: str = "+"
    discretization_binding: Optional[str] = None


class ObservableSpec(_ABIModel):
    """A scalar/field exposed via ``observe()``. Schema exists so an agent does not
    treat an expensive host-readback as a hot-path call."""
    name: str
    unit: str
    shape: tuple[int, ...] = ()
    location: str = "global"
    host_readback: bool = False         # True => crosses device->host (costly)
    needs_sync: bool = False            # True => forces a device synchronize
    time_tag: str = "t_{n}"
    diagnostic_only: bool = False


class Capabilities(_ABIModel):
    """Machine-readable, versioned self-description. Every solver provider returns one
    from ``capabilities()``; orchestrator/agent dispatch on it (not isinstance).

    ``state_access`` and ``deterministic`` are required: a provider must declare them
    honestly (no optimistic default), because coupling/restart safety and
    reproducibility decisions hinge on them.
    """
    abi_version: str = ABI_VERSION
    domain: str                         # particle | solid | fluid | multibody | field | ...
    method: str                         # dem | mpm | fem | mac | mbd | thermal | ...
    spec_schema_version: str = "0.1"

    # --- time stepping ---
    steppable: bool = True
    preferred_dt: Optional[float] = None
    dt_range: Optional[tuple[float, float]] = None
    cadence: Optional[str] = None
    supports_reiteration: bool = False  # can re-solve a step (implicit coupling)
    can_rollback: bool = False          # transactional accept/reject

    # --- state / restart (state_access required: safety-critical) ---
    state_access: StateAccess
    restart_fidelity: str = "exact"     # exact | lossy | observable_only

    # --- differentiability (exposed via a GradientProvider, NOT the step) ---
    differentiable: DiffMode = "none"

    # --- execution (deterministic required: GPU paths are often not) ---
    device: str = "cpu"
    precision: str = "fp32"
    deterministic: bool

    # --- coupling / observability ---
    coupling_fields: list[FieldSpec] = Field(default_factory=list)
    observables: list[ObservableSpec] = Field(default_factory=list)

    # --- problem support ---
    supported_bc: list[str] = Field(default_factory=list)
    supported_loads: list[str] = Field(default_factory=list)

    # --- honesty / safety ---
    cost_hint: Optional[str] = None     # e.g. "O(n) per step" | "minutes"
    failure_modes: list[str] = Field(default_factory=list)
    validity_domain: Optional[dict] = None   # surrogate: where it is trustworthy
    uncertainty: Optional[dict] = None


@runtime_checkable
class Solver(Protocol):
    """Base contract every solver provider satisfies (structural).

    Note: ``isinstance(x, Solver)`` only checks *name* presence (Protocol limitation),
    never signatures/return types — use it as a coarse guard, dispatch on
    ``capabilities()``.
    """
    @classmethod
    def from_spec(cls, spec, *, device: Optional[str] = None) -> "Solver": ...
    def capabilities(self) -> Capabilities: ...
    @classmethod
    def spec_schema(cls) -> dict: ...
    @property
    def time(self) -> float: ...
    def observe(self, name: str): ...   # return constrained by an ObservableSpec


@runtime_checkable
class SteppableSolver(Solver, Protocol):
    def preferred_dt(self) -> Optional[float]: ...
    def advance(self, dt: float) -> None: ...
    # Transactional re-solve (optional; advertised via Capabilities.can_rollback /
    # .supports_reiteration). Deferred until implicit coupling needs it:
    #   prepare_step(t, dt) / advance_candidate(dt) / accept_step() / reject_step()


@runtime_checkable
class RestartableSolver(Solver, Protocol):
    def state_access(self) -> StateAccess: ...
    def checkpoint(self, kind: str = "restart"): ...   # file-ref or in-memory snapshot
    def restore(self, ref) -> None: ...                # instance-level restore (rollback)


@runtime_checkable
class FieldSolver(Solver, Protocol):
    """Field physics (thermal/EM): hosted on a domain's discretisation, or standalone."""
    def bind(self, host_discretization, host_state_view) -> None: ...


@runtime_checkable
class ExternalSolver(Solver, Protocol):
    """External black-box time semantics (R6; no native instance yet)."""
    def advance_to(self, t: float) -> None: ...
    def next_output_time(self) -> float: ...
    def can_step(self, dt: float) -> bool: ...


@runtime_checkable
class GradientProvider(Protocol):
    """Differentiability as a *separate* capability (Codex): a native ``step()`` is not
    generally a differentiable tape. A domain registers a provider wrapping its diff
    forward + adjoint backend; ``inverse`` dispatches through these (not the
    production solver). Intentionally **not** a ``Solver`` subtype."""
    def parameters(self) -> dict: ...
    def compute_gradient(self, objective, wrt) -> dict: ...


__all__ = [
    "ABI_VERSION",
    "FieldSpec", "ObservableSpec", "Capabilities",
    "Solver", "SteppableSolver", "RestartableSolver", "FieldSolver",
    "ExternalSolver", "GradientProvider",
]
