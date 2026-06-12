# Beverloo Constants For Hopper Discharge

## Formula

Mass discharge rate for a circular flat-bottom orifice:

```text
W = C * rho_b * sqrt(g) * (D - k*d)^(5/2)
```

Definitions:

| Symbol | Meaning | Source |
|---|---|---|
| `W` | mass discharge rate | Beverloo et al. (1961), Beverloo law; see Mankoc et al. (2007) Eq. (1) for an open-access restatement |
| `C` | dimensionless discharge coefficient | Beverloo et al. (1961); Nedderman (1992), textbook discussion; exact page/equation needs manual check |
| `rho_b` | bulk/apparent density of the granular bed | Beverloo et al. (1961), Beverloo law |
| `g` | gravitational acceleration | Beverloo et al. (1961), Beverloo law |
| `D` | orifice diameter | Beverloo et al. (1961), Beverloo law |
| `d` | particle diameter | Beverloo et al. (1961), Beverloo law |
| `k` | dimensionless empty-annulus / shape coefficient | Brown & Richards interpretation as cited in Mankoc et al. (2007), Sec. I; Nedderman (1992), textbook discussion |

## Literature Values

| Quantity | Value | Status | Source location | Use in V&V |
|---|---:|---|---|---|
| exponent on effective orifice diameter | 2.5 | direct formula value | Beverloo et al. (1961), Beverloo formula; open-access restatement in Mankoc et al. (2007), Eq. (1) | hard gate candidate |
| `C` for common spherical/coarse grains | 0.58 APPROX | needs manual source check | Nedderman (1992), reported textbook value; exact page/table not available in current public lookup | advisory only until checked |
| `k` for common spherical/coarse grains | 1.5 APPROX | needs manual source check | Nedderman (1992), reported textbook value; exact page/table not available in current public lookup | advisory only until checked |
| `C` literature range | 0.55-0.65 APPROX | needs manual source check | Beverloo et al. (1961) coefficient range, also summarized in Mankoc et al. (2007), Sec. I; exact original table/page not available in current public lookup | advisory only until checked |
| `k` literature range | 1.0-3.0 APPROX | needs manual source check | Beverloo/Brown-Richards/Nedderman discussion summarized in Mankoc et al. (2007), Sec. I; exact original table/page not available in current public lookup | advisory only until checked |

## Applicability Notes

- Use only for gravity discharge of dry, cohesionless coarse grains through a flat circular orifice in a deep enough container where filling-height effects are negligible.
- The public open-access restatement by Mankoc et al. (2007), Eq. (1), states the Beverloo form and notes that the classical fit is normally tested for mono-sized samples with particle diameter larger than `0.5 mm`. Treat `0.5 mm` as traceable to Mankoc et al. (2007), Sec. I, not to the original Beverloo/Nedderman sources.
- The V&V checklist currently expects clogging/intermittency when `D/d < 5`. This threshold is plausible and common in silo-flow literature, but the exact public source location in Beverloo et al. (1961) or Nedderman (1992) still needs manual verification before using it as a hard numeric assertion.

## Implementation Guidance

For automated validation, do not hard-code `C = 0.58`, `k = 1.5`, or `D/d < 5` as source-certified constants until the original Beverloo/Nedderman pages are manually checked. A safe interim test can assert only the 5/2 power-law structure and compare flow rates against a user-supplied `(C, k)` pair whose provenance is recorded in the case file.
