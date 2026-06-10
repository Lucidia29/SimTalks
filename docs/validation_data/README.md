# Validation Data Package

This directory is for machine-readable or near-machine-readable public-literature benchmark data used by the DEM V&V cases.

Red-line handling in this package:

- No precise value is included unless its source location is identified.
- Values marked `APPROX` are not hard gate values.
- Missing original data are explicitly marked `需人工核对原文`.

## Files

| File | Benchmark case | Source | Data confidence |
|---|---|---|---|
| `kharaz_2001_oblique.csv` | T0-4 oblique impact | Kharaz, A.H., Gorham, D.A. & Salman, A.D. (2001). An experimental study of the elastic rebound of spheres. Powder Technology, 120(3), 281-291. | no numeric rows: original figure data unavailable; 需人工核对原文 |
| `beverloo_constants.md` | T1-2 hopper discharge | Beverloo, W.A., Leniger, H.A. & van de Velde, J. (1961). The flow of granular solids through orifices. Chemical Engineering Science, 15(3-4), 260-269. Nedderman, R.M. (1992). Statics and Kinematics of Granular Materials. Cambridge University Press. | formula structure direct; constants marked APPROX pending original page/table check |
| `lube_2004_column_collapse.md` | T1-5 column collapse | Lube, G., Huppert, H.E., Sparks, R.S.J. & Hallworth, M.A. (2004). Axisymmetric collapses of granular columns. Journal of Fluid Mechanics, 508, 175-199. | scaling-law candidate only; coefficients marked APPROX pending original figure/formula check |
| `zhou_2002_repose.md` | T1-1 angle of repose | Zhou, Y.C., Xu, B.H., Yu, A.B. & Zulli, P. (2002). An experimental and numerical study of the angle of repose of coarse spheres. Powder Technology, 125(1), 45-54. | no numeric formula: original formula and ranges unavailable; 需人工核对原文 |

## Public Sources Consulted

- Mankoc, C., Janda, A., Arevalo, R., Pastor, J.M., Zuriguel, I., Garcimartin, A. & Maza, D. (2007). The flow rate of granular materials through an orifice. arXiv:0707.4550. Used only as an open-access restatement of Beverloo Eq. (1) and as context for applicability; not a replacement for Beverloo/Nedderman.
- Staron, L. & Hinch, E.J. (2005). Study of the collapse of granular columns using DEM numerical simulation. arXiv:physics/0501022. Used only as open-access secondary confirmation that Lube et al. reported axisymmetric runout scaling laws; not a replacement for Lube et al. (2004).

## Manual Check Queue

1. Digitize Kharaz et al. (2001) oblique-impact plot(s) for aluminum-oxide spheres: incidence angle, rebound angle, tangential restitution, and figure number. Every digitized value must be marked `APPROX`.
2. Verify Beverloo/Nedderman exact source locations for `C`, `k`, and any `D/d` clogging threshold used as a hard V&V value.
3. Verify Lube et al. (2004) exact figure/formula number and coefficients for the axisymmetric runout law.
4. Extract Zhou et al. (2002) repose-angle formula, coefficients, particle-size range, and container-size-effect limits from the original paper.

<!-- codex_002 done -->
