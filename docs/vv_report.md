# V&V Report

- Generated: 2026-06-11
- Registry: schema 1.0, updated 2026-06-11
- Pytest results: .report.json

## 1. Pass Matrix

| Layer | GREEN | RED | YELLOW | GRAY | NOT_IMPLEMENTED | Pass Rate |
| --- | --- | --- | --- | --- | --- | --- |
| physics | 28 | 0 | 0 | 8 | 6 | 66.7% |
| agent | 6 | 0 | 0 | 0 | 0 | 100.0% |
| mcp | 4 | 0 | 0 | 0 | 0 | 100.0% |
| integration | 4 | 0 | 0 | 0 | 0 | 100.0% |

## 2. Cases by Layer

### physics

| ID | Tier | Title | Reference | Status | Pass Criteria |
| --- | --- | --- | --- | --- | --- |
| PHYS-BOND-REG | T0 | Bond kernel regression guards | D6 adversarial review findings | GREEN | All four regression tests pass |
| PHYS-CLUMP | T0 | Multi-sphere clumps (rigid clusters) | Conservation laws; rigid-body dynamics with gyroscopic term | GREEN | Momentum conserved; KE+L conserved in torque-free precession; checkpoint roundtrip bitwise |
| PHYS-INJECT | T0 | Particle injection and INACTIVE mask | Self-consistency (injection semantics) | GREEN | Rate within 15%; min pairwise distance >= 2R; settled fraction > 80% |
| PHYS-MATERIAL | T0 | Multi-material pair-table routing | Hertz E* combination; harmonic-mean G* | GREEN | Combination rules correct; scalar path bitwise matches; two-species restitution differs |
| PHYS-MESH | T0 | Triangle-mesh boundary contact | T0-5 analytic (incline); T0-14 scope (mesh geometry) | GREEN | Floor state matches box-wall; friction angle correct; drag displacement > 0; hopper contains |
| PHYS-MULTIMESH | T0 | Multi-mesh boundaries | Self-consistency | GREEN | Sphere rests on upper plate; paddle sweeps sphere; checkpoint preserves both meshes |
| PHYS-OPENFACE | T0 | Domain outflow (open faces) | EDEM semantics | GREEN | Falls through; removed_count correct; stopped interacting; periodic+open conflict rejected |
| PHYS-PSD | T0 | Particle size distributions | Kolmogorov-Smirnov test; truncated distribution theory | GREEN | KS distance < 0.012; moments recovered; pack_poly overlap < 2% |
| T0-1 | T0 | Free-fall integration | Elementary kinematics | GREEN | Relative position error < 1e-4; velocity exact for symplectic Euler |
| T0-10 | T0 | Bond tensile/bending failure | Potyondy & Cundall 2004 (bond failure criteria) | GREEN | Break force error < 3%; root-failure location correct |
| T0-11 | T0 | Contact heat conduction (two-sphere) | Batchelor & O'Brien, Proc. R. Soc. Lond. A 355 (1977) | NOT_IMPLEMENTED | Conductance error < 1% |
| T0-12 | T0 | 1D granular chain heat conduction | 1D Fourier conduction (analytical) | NOT_IMPLEMENTED | Temperature profile error < 2% |
| T0-13 | T0 | Timestep convergence order | Rayleigh time step; Hertz analytic contact time | GREEN | Safety=0.2 restitution error < 5%; finer dt converges; overlap converges |
| T0-14 | T0 | Polyhedra contact (GJK/EPA) | Analytic geometry | NOT_IMPLEMENTED | Penetration < tolerance; static rest stable |
| T0-15 | T0 | Periodic boundary (position wrap) | Periodic boundary invariants | GREEN | Velocity unchanged atol=1e-7; energy drift < 1e-6; no force on periodic axis |
| T0-16 | T0 | Deterministic restart (checkpoint bit-identity) | Self-consistency (determinism) | GREEN | max\|dx\| = max\|dv\| = 0 (bitwise); contact ids/xi_t/th_r preserved |
| T0-2 | T0 | Normal restitution (linear spring-dashpot) | Schwager & Poschel, Granular Matter 9, 465 (2007) | GREEN | e error < 1% |
| T0-3 | T0 | Hertz head-on impact | Hertz (1882); Johnson, Contact Mechanics (1985) | GREEN | delta_max error < 1%; contact time error < 1.5% |
| T0-4 | T0 | Oblique impact (Mindlin tangential history) | Kharaz et al. 2001 (experimental); Maw-Barber-Fawcett theory | GREEN | e_t RMS < 3% (>=9 deg); dip at 15-25 deg; rebound angle < 0 in 10-30 deg window; gross-sliding < 2% |
| T0-5 | T0 | Sliding friction critical angle | Coulomb statics; tan(theta_c) = mu_s | GREEN | Static drift < 1e-5; slides above critical angle |
| T0-6 | T0 | Rolling resistance critical angle (EPSD) | Ai, Chen, Rotter & Ooi, Powder Tech. 206 (2011) | GREEN | Static drift < 1e-5; rolls above critical angle |
| T0-7 | T0 | Energy conservation (elastic multi-sphere) | Energy conservation invariant | GREEN | Free-flight drift < 1e-3; in-contact excursion < 2e-2 |
| T0-8 | T0 | Momentum and angular momentum conservation | Conservation laws (internal forces only) | GREEN | Linear momentum drift < 1e-5; angular momentum drift < 2e-3 of scale |
| T0-9 | T0 | Bonded cantilever deflection (BPM) | Potyondy & Cundall 2004; Euler-Bernoulli beam theory | GREEN | Discrete-exact error < 2%; continuum EB error < 15% (N=10 discretization) |
| T1-1 | T1 | Repose angle (glass beads) | Zhou, Xu, Yu & Zulli, Powder Tech. 125 (2002) | GREEN (validated externally (see notes)) | Angle within +/-3 deg of experimental; R2 >= 0.986 |
| T1-10 | T1 | Rolling clump on inclined plane (analytical angular velocity) | Salomon et al., Data in Brief 53 (2024); Zenodo 10.5281/zenodo.10411062 | GREEN | Angular velocity error < 5% vs analytical solution; regime transition spread < 2% |
| T1-11 | T1 | Inclined plate bulk sliding angle | EDEM Inclined Plate Calibration Kit (Altair); Coetzee, Powder Tech. 310 (2017) | GRAY (not tested) | Bulk sliding angle within +/-3 deg of calibrated value; residual heap shape qualitatively correct |
| T1-12 | T1 | Particle segregation in rotating drum (size ratio) | Cantelaube & Bideau, Europhys. Lett. 30 (1995); Liao & Hsiau, Powder Tech. 178 (2008) | GREEN (validated externally (see notes)) | \|S\| > 0.05 (measurable segregation); no leakage; sign of S regime-dependent |
| T1-2 | T1 | Beverloo hopper discharge | Beverloo et al., Chem. Eng. Sci. 15 (1961); Nedderman (1992) | GREEN (validated externally (see notes)) | C = 0.58-0.65; rate within +/-10%; level-independence < 3% |
| T1-3 | T1 | Rotating drum flow regimes | Mellmann, Powder Tech. 118 (2001); GDR MiDi, EPJE 14 (2004) | NOT_IMPLEMENTED | Flow regime classification correct; rolling dynamic repose angle +/-3 deg |
| T1-4 | T1 | Random close packing (monodisperse) | Scott & Kilgour, J. Phys. D 2 (1969); RCP ~ 0.634 | GREEN | phi in [0.62, 0.66] |
| T1-5 | T1 | Granular column collapse | Lube et al., J. Fluid Mech. 508 (2004); Lajeunesse et al., PoF 17 (2005) | GRAY (not tested) | Scaling exponent and coefficient within literature band |
| T1-6 | T1 | Silo wall pressure (Janssen) | Janssen, Z. Ver. Dtsch. Ing. 39 (1895) | NOT_IMPLEMENTED | Saturation pressure +/-10% |
| T1-8 | T1 | Single-sphere sedimentation (drag law) | Stokes analytical; Schiller & Naumann correlation | NOT_IMPLEMENTED | Terminal velocity error < 2% |
| T1-9 | T1 | FCC packing: lattice geometry + contact detection (Z=12, phi=0.7405) | FCC lattice constants: Kittel, Introduction to Solid State Physics (coordination 12, phi=pi/(3 sqrt(2))). Hertz-FCC effective moduli / K~p^(1/3) scaling: Makse, Gland, Johnson & Schwartz, Phys. Rev. Lett. 83 (1999) 5070. | GREEN | Phase 1: packing fraction within 1e-4 of pi/(3 sqrt(2))=0.74048; interior coordination Z=12 for all interior spheres. Phase 2: wall pressure p ~ delta^1.5 (Hertz exponent 1.35-1.6); measured/affine-Voigt pressure ratio 0.6-1.0 (FCC near upper bound); six-plate isotropy spread < 0.15; K=(2/3)E* sqrt(delta/R) ~ p^(1/3). |
| T2-1 | T2 | Weak scaling throughput (particle-per-second vs N) | Self-consistency (performance scaling law) | GRAY (not tested) | pps within 20% of recorded baseline at each N; no regression > 20% |
| T2-2 | T2 | Contact detection scaling vs density | Self-consistency (algorithmic complexity) | GRAY (not tested) | Contact search < 40% of total step time at packing fraction 0.5; scales sub-quadratically with N |
| T3-CHUTE | T3 | Transfer chute (belt-to-belt) | EDEM/Rocky transfer chute tutorial; Roberts, Bulk Solids Handling 23 (2003) | GRAY (not tested) | Stream lands within target zone; no spillage; steady-state mass flow rate converged within 5% |
| T3-DRUM | T3 | Rotating drum flow regime classification (industrial scale) | Mellmann, Powder Tech. 118 (2001); EDEM Rotating Drum Calibration Kit | GRAY (not tested) | Correct regime classification at 3+ rotation speeds; dynamic angle of repose within +/-3 deg |
| T3-HOPPER-FLOW | T3 | Hopper flow pattern classification (funnel vs mass flow) | Jenike, Gravity Flow of Bulk Solids (1961); LIGGGHTS-PFM hopper examples | GRAY (not tested) | Correct flow regime classification; no arching for design conditions; velocity profile shape matches regime |
| T3-SCREEN | T3 | Vibrating screen separation efficiency | Rocky DEM Vibrating Screen tutorial (Ansys 2025 R2); Cleary et al., Minerals Eng. 22 (2009) | GRAY (not tested) | Screening efficiency within +/-10% of reference; underflow d50 < mesh aperture; overflow contains < 5% undersize |
| T3-SCREW | T3 | Screw conveyor (industrial benchmark) | EDEM benchmark case (public geometry + parameters) | GREEN (validated externally (see notes)) | Finite; steady-state throughput converged; 303M pps baseline |

### agent

| ID | Tier | Title | Reference | Status | Pass Criteria |
| --- | --- | --- | --- | --- | --- |
| AGENT-EXAMPLES | gate | Example scene library (executable documentation) | Self-consistency (examples = API spec) | GREEN | All examples validate; all examples run finite with n_particles > 0 |
| AGENT-LOOP | gate | Full agent loop (schema -> validate -> run -> query -> verdict) | Agent-native architecture (README) | GREEN | All six steps return structured data; verdict inputs are actionable |
| AGENT-ROUNDTRIP | gate | Scene JSON round-trip idempotency | Agent workflow contract | GREEN | model_dump -> model_validate succeeds; model_dump_json -> model_validate_json succeeds |
| AGENT-RUN | gate | Scene run end-to-end (JSON in, report out) | Runner contract | GREEN | Report has finite=True, n_particles > 0, energy_history populated |
| AGENT-SCHEMA | gate | Scene schema export and self-description | JSON Schema spec; simtalks schema completeness | GREEN | Title=Scene; contains all component defs; export is valid JSON Schema |
| AGENT-VALIDATE | gate | Scene validation with field-addressed errors | Pydantic validation; simtalks domain rules | GREEN | Unknown material caught; bad domain caught; missing kn caught; PSD errors caught; all schema validation errors surfaced |

### mcp

| ID | Tier | Title | Reference | Status | Pass Criteria |
| --- | --- | --- | --- | --- | --- |
| MCP-RUN-QUERY | gate | MCP run_scene + query_state cycle | MCP server contract | GREEN | Report finite; n_active correct; query returns time > 0 and valid bounds |
| MCP-SCHEMA | gate | MCP get_scene_schema tool | MCP server contract | GREEN | Returns dict with title=Scene |
| MCP-VALIDATE | gate | MCP validate_scene tool | MCP server contract | GREEN | Good scene valid; bad scene invalid with error mentioning the bad field |
| MCP-VV-GATE | gate | MCP run_vv_gate tool | MCP server contract | GREEN | Returns {green: bool, exit_code: int, summary: list} |

### integration

| ID | Tier | Title | Reference | Status | Pass Criteria |
| --- | --- | --- | --- | --- | --- |
| INT-CHECKPOINT | gate | Checkpoint / restart integrity | Checkpoint contract | GREEN | Bit-identical continuation; contact history preserved; periodic+mesh survive |
| INT-H5IO | gate | HDF5 I/O (clean-room format) | docs/result_format_spec.md | GREEN | Frames round-trip; attrs present; h5py re-open succeeds |
| INT-MESH-ASSETS | gate | Mesh geometry assets (STL self-checks) | gen_mesh_assets.py specifications | GREEN | All 6 meshes valid; normals correct; bboxes match; boundary simulation works |
| INT-PSD-WIRING | gate | PSD schema-to-runner wiring | Schema-runner integration contract | GREEN | Radii preserved; mass = 4/3 pi rho r^3; k_slots scaled; RNG streams independent |

## 3. Failed / Yellow Case Details

No RED or YELLOW cases.
## External Validations

| ID | Title | Status Note | Notes |
| --- | --- | --- | --- |
| T1-1 | Repose angle (glass beads) | validated externally (see notes) | Run via scripts/t1_repose.py on cloud GPU; results in docs/report_t1_repose/ |
| T1-2 | Beverloo hopper discharge | validated externally (see notes) | Run via scripts/t1_beverloo.py on cloud GPU; results in docs/report_t1_beverloo/ |
| T1-12 | Particle segregation in rotating drum (size ratio) | validated externally (see notes) | Run via scripts/case_drum_segregation.py; results in docs/report_t1_drum/. Measured \|S\| = 0.069 (within 0.05-0.30 literature band). Observed inverse segregation (large-to-core) consistent with low-Fr boundary regime; mass-dependent damping artefact also plausible — see ISSUES.md. |
| T3-SCREW | Screw conveyor (industrial benchmark) | validated externally (see notes) | Run via scripts/case_screw_conveyor.py; results in docs/report_screw/ |

## Known Limitations

| ID | Title | Notes |
| --- | --- | --- |
| T0-11 | Contact heat conduction (two-sphere) |  |
| T0-12 | 1D granular chain heat conduction |  |
| T0-14 | Polyhedra contact (GJK/EPA) |  |
| T1-3 | Rotating drum flow regimes |  |
| T1-6 | Silo wall pressure (Janssen) |  |
| T1-8 | Single-sphere sedimentation (drag law) | Requires CFD-DEM (C stream) |
