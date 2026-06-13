# F2 Gate Result

anchor | measured | gold | error | status
--- | ---: | ---: | ---: | ---
barycentric force balance abs | 9.222205e-16 | < 1.000000e-12 | - | PASS
barycentric moment balance abs | 9.420555e-16 | < 1.000000e-12 | - | PASS
barycentric expected nodal abs | 6.826969e-16 | < 1.000000e-12 | - | PASS
compression settlement rel | 1.458236e-06 | < 2.000000e-02 | - | PASS
F2 Hertz force residual rel | 2.701796e-16 | < 1.000000e-12 | - | PASS
F2 delta mg/k vs static rel | 4.550047e-13 | < 2.000000e-02 | - | PASS
F2 static delta vs EA/H rel | 2.607537e-11 | < 2.000000e-02 | - | PASS
F2 minus F1 settlement follows delta rel | 0.000000e+00 | < 1.000000e-12 | - | PASS
F2 contact force per particle | 1.284126e-02 | mg | 2.701796e-16 | PASS
F2 FEM surface delta | 1.284126e-05 | 1.284126e-05 | 4.550047e-13 | PASS
F2-F1 particle settlement delta | 1.284126e-05 | 1.284126e-05 | 0.000000e+00 | PASS
pytest bidirectional V&V | exit 0 | exit 0 | - | PASS
sim.py zero diff | clean | clean | - | PASS

## Pytest Output

```text
.....                                                                    [100%]
============================== warnings summary ===============================
..\..\..\Users\Rui\AppData\Local\Python\pythoncore-3.14-64\Lib\site-packages\_pytest\cacheprovider.py:475
  C:\Users\Rui\AppData\Local\Python\pythoncore-3.14-64\Lib\site-packages\_pytest\cacheprovider.py:475: PytestCacheWarning: could not create cache path C:\_Projects\SimTalks\fem\.pytest_cache\v\cache\nodeids: [WinError 183] 当文件已存在时，无法创建该文件。: 'C:\\_Projects\\SimTalks\\fem\\.pytest_cache\\v\\cache'
    config.cache.set("cache/nodeids", sorted(self.cached_nodeids))

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
5 passed, 1 warning in 8.61s
```

## sim.py Diff Check

```text

```
