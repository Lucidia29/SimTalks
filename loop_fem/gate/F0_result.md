# F0 Gate Result

anchor | measured | gold | error | status
--- | ---: | ---: | ---: | ---
numpy patch P1 stress | 6.120374e-15 | 1.000000e-12 | 6.120374e-15 | PASS
numpy patch P2 interior | 2.441513e-15 | 1.000000e-12 | 2.441513e-15 | PASS
numpy grad sum | 9.037626e-16 | 1.000000e-12 | 9.037626e-16 | PASS
numpy wave speed n=80 | 1.005897e+00 | 1.000000e+00 | 5.897007e-03 | PASS
numpy wave convergence e120<=e40 | 4.524101e-03 | 9.467243e-03 | -4.943143e-03 | PASS
numpy axial f1 | 2.499878e-01 | 2.500000e-01 | 4.860066e-05 | PASS
numpy energy drift | 1.697446e-09 | 1.000000e-02 | 1.697446e-09 | PASS
numpy rigid force | 0.000000e+00 | 1.000000e-12 | 0.000000e+00 | PASS
numpy rigid momentum | 3.103168e-17 | 1.000000e-12 | 3.103168e-17 | PASS
numpy rigid energy | 6.938894e-18 | 1.000000e-12 | 6.938894e-18 | PASS
numpy rigid strain | 1.199264e-30 | 1.000000e-12 | 1.199264e-30 | PASS
FemSolid vs numpy transient | 3.286460e-04 | 1.000000e-03 | 3.286460e-04 | PASS
