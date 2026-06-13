# F1 Gate Result

anchor | measured | gold | error | status
--- | ---: | ---: | ---: | ---
barycentric force balance abs | 9.222205e-16 | < 1.000000e-12 | - | PASS
barycentric moment balance abs | 9.420555e-16 | < 1.000000e-12 | - | PASS
barycentric expected nodal abs | 6.826969e-16 | < 1.000000e-12 | - | PASS
compression settlement rel | 1.458236e-06 | < 2.000000e-02 | - | PASS
compression settlement | 9.999985e-05 | 1.000000e-04 | 1.458236e-06 | PASS
pytest coupling V&V | exit 0 | exit 0 | - | PASS

## Pytest Output

```text
......                                                                   [100%]
============================== warnings summary ===============================
..\..\..\Users\Rui\AppData\Local\Python\pythoncore-3.14-64\Lib\site-packages\_pytest\cacheprovider.py:475
  C:\Users\Rui\AppData\Local\Python\pythoncore-3.14-64\Lib\site-packages\_pytest\cacheprovider.py:475: PytestCacheWarning: could not create cache path C:\_Projects\SimTalks\fem\.pytest_cache\v\cache\nodeids: [WinError 183] 当文件已存在时，无法创建该文件。: 'C:\\_Projects\\SimTalks\\fem\\.pytest_cache\\v\\cache'
    config.cache.set("cache/nodeids", sorted(self.cached_nodeids))

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
6 passed, 1 warning in 1.97s
```
