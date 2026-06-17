# 任务编号: codex_D01_mbd_analytic_refs

## 目标
为 MBD（多刚体动力学）模块的 V&V 提供一个**解析参考解工具库** `scripts/mbd_ref.py`
和它的自检测试 `tests/test_mbd_ref.py`。纯 numpy，零其他依赖（仓库没有 scipy，禁止引入）。

## 上下文
本仓库 simtalks 正在开发 MBD 模块（铰接刚体 + 驱动约束，simtalks/mbd/，由另一个 agent 实现）。
MBD 求解器的验证测试需要与教科书解析解对照。你负责解析解侧，与求解器实现完全独立。
仓库测试惯例可参考 tests/test_t0.py（直接函数式 pytest，无 conftest，无自定义 marker）。
tests 导入 scripts 的先例：tests/test_t0_4.py 的 `from scripts.kharaz_oblique import ...`。

## 交付物

### 1. `scripts/mbd_ref.py` — 四组纯函数（全部 float64，可向量化的尽量向量化）

**(a) 大摆角物理摆周期**
```python
def pendulum_period(I_pivot: float, m: float, g: float, d: float, theta0: float) -> float
```
物理摆（绕固定水平轴转动的刚体），I_pivot = 绕铰轴的转动惯量，d = 铰点到质心距离，
theta0 = 初始摆角（静止释放，rad，0 < theta0 < pi）。
公式：T = 4 * sqrt(I_pivot / (m*g*d)) * K(k)，k = sin(theta0/2)。
完全椭圆积分 K(k) 用 AGM（算术-几何平均）实现：
K(k) = pi / (2 * agm(1, sqrt(1-k^2)))，AGM 迭代到 |a-b| < 1e-15。
同时提供小角频率 `pendulum_small_omega(I_pivot, m, g, d) = sqrt(m*g*d/I_pivot)`。

**(b) 匀速驱动摆的驱动力矩**
```python
def driven_pendulum_torque(I_pivot, m, g, d, omega, theta0, t) -> np.ndarray
```
摆以恒定角速度 omega 被驱动：theta(t) = theta0 + omega*t（theta 从竖直向下位置量起，
重力沿 -y）。所需驱动力矩 tau(t) = I_pivot*thetaddot + m*g*d*sin(theta(t))，
恒速时 thetaddot = 0，故 tau(t) = m*g*d*sin(theta0 + omega*t)。t 可为数组。

**(c) 曲柄滑块机构运动学（无偏置，平面）**
```python
def slider_crank_kinematics(r, l, omega, theta0, t) -> dict
```
曲柄长 r，连杆长 l（l > r），曲柄匀速 omega，theta(t) = theta0 + omega*t。
滑块沿 x 轴。返回 dict，键：
- "theta": theta(t)
- "x": 滑块位置 x = r*cos(theta) + sqrt(l^2 - r^2*sin(theta)^2)
- "v": dx/dt（解析微分，不许用有限差分）
- "a": d2x/dt2（解析微分）
- "phi": 连杆角 phi = arcsin(r*sin(theta)/l)（连杆与 x 轴夹角，符号约定写进 docstring）
t 可为数组。

**(d) 复摆双摆参考轨迹（两根均匀杆）**
```python
def double_pendulum_reference(L1, L2, m1, m2, g, theta1_0, theta2_0, t_end, dt) -> dict
```
两根均匀细杆，角度从竖直向下量起，静止释放。运动方程用如下矩阵形式
（M(q) qdd + C(q, qd) = 0）：
- M11 = (m1/3 + m2) * L1^2
- M12 = M21 = 0.5 * m2 * L1 * L2 * cos(theta1 - theta2)
- M22 = (m2/3) * L2^2
- C1 = 0.5*m2*L1*L2*sin(theta1-theta2)*thetad2^2 + (m1/2 + m2)*g*L1*sin(theta1)
- C2 = -0.5*m2*L1*L2*sin(theta1-theta2)*thetad1^2 + (m2/2)*g*L2*sin(theta2)
用手写经典 RK4 定步长积分（步长 dt），返回 dict：
"t", "theta1", "theta2", "thetad1", "thetad2", "energy"（总机械能时间序列，
动能用同一组广义坐标推导：KE = 0.5*qd^T M qd；势能以铰点为零参考，
PE = -(m1/2 + m2)*g*L1*cos(theta1) - (m2/2)*g*L2*cos(theta2)）。

### 2. `tests/test_mbd_ref.py` — 自检测试（机械可查）
- 摆周期：theta0→0 极限收敛到 2*pi/pendulum_small_omega（theta0=1e-4 时相对差 < 1e-6）；
  theta0=pi/2 时 K(sin(pi/4)) 与已知值 1.85407467730137（Abramowitz & Stegun）相对差 < 1e-12。
- 曲柄滑块：l/r → 1e6 时 x(t) - 常数项 收敛到简谐 r*cos(theta)（相对差 < 1e-4）；
  v、a 与对 x 的中心差分一致（相对差 < 1e-6，用 dt=1e-6 差分步）；
  theta=0 时 x = r + l，theta=pi 时 x = l - r（精确）。
- 驱动力矩：theta=0/pi 时 tau=0，theta=pi/2 时 tau = m*g*d（精确）。
- 双摆：能量漂移 |E(t)-E(0)|/|E(0)| < 1e-8（dt=1e-5, t_end=2.0, L1=L2=1, m1=m2=1, g=9.81,
  theta1_0=0.5, theta2_0=-0.3）；
  退化检查：m2→1e-12 时 theta1 轨迹与单杆复摆（用 (a) 的周期）一致：
  theta1_0=0.3 静止释放，首个过零时间与 T/4 相对差 < 1e-3。
- RK4 收敛阶：双摆同一工况 dt 与 dt/2 的末态误差比接近 16（在 [8, 32] 区间内即可）。

## 红线
- 只准创建/修改这两个文件：`scripts/mbd_ref.py`、`tests/test_mbd_ref.py`。
- 不许 import scipy/sympy/matplotlib——只有 numpy 和标准库。
- 不许改动 simtalks/ 下任何文件、其他 tests、pyproject.toml。
- 所有公式保持与本简报一致；如果你推导发现简报公式有误，**不要自行改公式**，
  在文件头部注释里写明疑点并按简报实现（自检测试若因此失败，如实报告）。

## 验收标准
```
.\.venv\Scripts\python.exe -m pytest tests\test_mbd_ref.py -q   # 全绿
.\.venv\Scripts\python.exe -m pytest tests -q                    # 不引入新失败
```

## 完成动作
写完后在 `scripts/mbd_ref.py` 末尾追加一行注释: `# <!-- codex_D01 done -->`
