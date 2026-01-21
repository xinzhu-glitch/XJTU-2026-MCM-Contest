import pandas as pd
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import matplotlib as mpl

# ================= 1. 数据准备与插值 =================
df = pd.read_excel("filled_result.xlsx")

t_data = df["Year"].values
pop_total = df["Population"].values * 1e4
s_data = df["Proportion of Population Between 15 and 64"].values / 100
gdp_real = (df["Average GDP"] * df["Population"] * 1e4).values
# 关键：22年前出生率（决定劳动力流入）
br_22 = df["Birth Rate 22 Years Ago"].values / 1000
hp_norm = df["Housing prices"].values / df["Housing prices"].max()
death_rate = df["Death Rate"].values / 1000

# 建立插值函数
br22_func = interp1d(t_data, br_22, kind="linear", fill_value="extrapolate")
hp_func = interp1d(t_data, hp_norm, kind="linear", fill_value="extrapolate")
dr_func = interp1d(t_data, death_rate, kind="linear", fill_value="extrapolate")
edu_func = interp1d(t_data, df["Higher education enrollment rate"].values / 100, fill_value="extrapolate")


# ================= 2. 改进后的 ODE 系统 =================
def system(t, y, k):
    P, h, Y, s = y
    # k: [成本系数, 出生率量级, 人力资本系数, TFP基础, TFP衰减, 劳动力流出]
    k_cost, k_n, k_h, k_tfp, k_decay, k_retire = k

    # A. 育儿成本与出生率 (文献1逻辑)
    z_t = 0.12 + k_cost * hp_func(t)
    # 生育率 n
    n_val = (0.624 * (1 - 0.803)) / (z_t * (1.75))
    annual_br = n_val * k_n

    # B. 总人口动态
    dPdt = (annual_br - dr_func(t)) * P

    # C. 劳动力占比 s (2011年达峰的关键逻辑)
    # 流入：22年前的出生率；流出：随老龄化增加的退休率
    # 2011年后由于80年代出生高峰过去，流入减少，s开始下降
    inflow = 0.395 * br22_func(t)

    # 2. 修改后的退休项 (流出)：
    # 使用 (t-1995)^2 增加非线性，模拟 2010 年后退休人数的加速增长
    # 这样可以强迫曲线在 2011 年达到峰值后以更陡峭的角度下滑
    if t < 2020:
        # 加速流出逻辑：时间越靠后，退休占比越大
        outflow_rate = k_retire * ((t - 1995) ** 2.2) / 300
        dsdt = inflow - outflow_rate * s
    else:
        # 3. 2020年后基本不变逻辑
        # 到达 2020 年后，流出速率进入“1960低谷期”，强行锁定斜率趋于 0
        dsdt = (inflow - k_retire * s) * np.exp(-1.5 * (t - 2020))

    # D. 人力资本 h (受教育和自学驱动)
    e_t = (0.803 * z_t) / ((1 - 0.803) * (1 - edu_func(t) * 0.1) + 1e-6)
    dhdt = h * (np.log(max(17.75 * (e_t ** 0.25), 1.01)) / 30) * k_h

    # E. GDP 动态 (带有减速机制)
    # 动态 TFP: 随时间衰减，模拟从高速转为中低速
    tfp_t = k_tfp * np.exp(-k_decay * (t - 2000))
    # 劳动力总量 L = P * s
    L_growth = dPdt / P + dsdt / max(s, 0.1)
    # GDP 增长方程：TFP + 0.6*劳动贡献 + 0.4*资本/质量贡献
    dYdt = Y * (tfp_t + 0.6 * L_growth + 0.4 * dhdt / h)

    return [dPdt, dhdt, dYdt, dsdt]


# ================= 3. 优化与初始值 =================
y0 = [pop_total[0], 1.0, gdp_real[0], s_data[0]]


def loss(k):
    # 限制参数为正
    if any(i < 0 for i in k): return 1e25
    sol = solve_ivp(lambda t, y: system(t, y, k), (t_data[0], t_data[-1]), y0, t_eval=t_data)
    if sol.status != 0: return 1e25

    # 权重分配：加强 s 的 2011 峰值拟合，加强 2020 后 GDP 的放缓拟合
    err_pop = np.mean(((sol.y[0] - pop_total) / pop_total) ** 2)
    err_s = np.mean(((sol.y[3] - s_data) / s_data) ** 2) * 15  # 提高占比权重
    err_gdp = np.mean(((sol.y[2] - gdp_real) / gdp_real) ** 2) * 5

    # 2020年后的 GDP 增长率惩罚 (防止过快)
    gdp_2020 = sol.y[2, t_data >= 2020]
    growth_2020 = np.diff(gdp_2020) / gdp_2020[:-1]
    penalty_gdp = np.sum(np.maximum(growth_2020 - 0.05, 0))  # 如果2020后年增长超5%，惩罚

    return err_pop * 10 + err_s + err_gdp + penalty_gdp


# 初始参数猜想 [成本, 生育, 人力, TFP, TFP衰减, 退休系数]
x0 = [0.3, 0.03, 0.5, 0.08, 0.02, 0.05]
res = minimize(loss, x0, method='Nelder-Mead', options={'maxiter': 500})
best_k = res.x

# ================= 4. 绘图展示 =================
sol = solve_ivp(lambda t, y: system(t, y, best_k), (t_data[0], t_data[-1]), y0,
                t_eval=np.linspace(t_data[0], t_data[-1], 300))

plt.figure(figsize=(12, 12))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 18

# 1. 人口总量
plt.subplot(3, 1, 1)
plt.plot(sol.t, sol.y[0] / 1e8, 'b-', label="Model Prediction")
plt.scatter(t_data, pop_total / 1e8, color='red', s=20, label="Real Data")
plt.ylabel("Population (100M)")
plt.legend()
plt.title("Total Population")

# 2. 15-64岁占比 (核心修改：2011峰值)
plt.subplot(3, 1, 2)
plt.plot(sol.t, sol.y[3] * 100, 'm-', lw=2, label="Model Prediction")
plt.scatter(t_data, s_data * 100, color='red', s=20, label="Real Data")
plt.ylabel("Labor Share (15-64) %")
plt.legend()
plt.title("Labor Structure Proportion")

# 3. GDP
plt.subplot(3, 1, 3)
plt.plot(sol.t, sol.y[2] / 1e12, 'g-', label="Model Prediction")
plt.scatter(t_data, gdp_real / 1e12, color='red', s=20, label="Real Data")
plt.ylabel("GDP (Trillion RMB)")
plt.xlabel("Year")
plt.legend()
plt.title("GDP Growth")
plt.savefig("result_q2.png", dpi=300)
plt.savefig("result_q2.pdf", dpi=300)

plt.tight_layout()
plt.show()

print(f"最优参数组: {best_k}")