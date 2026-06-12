# Lube 2004 Axisymmetric Granular Column Collapse

## Definitions

| Symbol | Meaning | Source |
|---|---|---|
| `h0` | initial column height | Lube et al. (2004), experimental setup |
| `r0` | initial column radius | Lube et al. (2004), experimental setup |
| `a = h0/r0` | initial aspect ratio | Lube et al. (2004), runout scaling |
| `r_inf` | final deposit radius/runout radius | Lube et al. (2004), runout scaling |
| `Delta_r/r0 = (r_inf - r0)/r0` | normalized runout distance | Lube et al. (2004), runout scaling |

## Runout Scaling Candidate

The following piecewise law is the commonly cited Lube et al. axisymmetric runout scaling. Because the original JFM PDF/figure was not accessible in this session, all coefficients and transition aspect ratios below are marked `APPROX` and must be manually checked against the original figure/formula before becoming hard gate values.

```text
Delta_r/r0 = 1.24 * a              for a < 1.7
Delta_r/r0 = 1.6 * a^(1/2)         for a > 1.7
```

| Branch | Formula | Aspect-ratio interval | Status | Source location |
|---|---|---:|---|---|
| squat/intermediate columns | `Delta_r/r0 = 1.24 APPROX * a` | `a < 1.7 APPROX` | needs manual source check | Lube et al. (2004), runout scaling figure/formula; secondary open-access confirmation that Lube et al. reported axisymmetric runout scaling appears in Staron & Hinch (2005), Sec. III |
| tall columns | `Delta_r/r0 = 1.6 APPROX * a^(1/2)` | `a > 1.7 APPROX` | needs manual source check | Lube et al. (2004), runout scaling figure/formula; secondary open-access confirmation that Lube et al. reported axisymmetric runout scaling appears in Staron & Hinch (2005), Sec. III |

## V&V Use

- Do not use the numeric coefficients as hard pass/fail thresholds until `Lube et al. (2004)` original figure/formula number is checked.
- For interim development, use this file only to shape the expected API: a case result should report `a`, `r0`, `r_inf`, and `Delta_r/r0`, and should support a two-branch comparison model.
- Acceptance should compare fitted exponent and prefactor over multiple `a` values, not a single runout point.
