# 基于内生生育率的人口-经济动态演化模型 (EDM-EF)

## 1. 模型背景

本模型基于 **内生生育率理论 (Endogenous Fertility)**，结合中国 2000-2024 年的宏观数据（人口、GDP、15-64岁劳动力占比、房价、教育水平），构建了一套常微分方程组 (ODEs)。模型核心在于通过“育儿成本”调节生育行为，并利用“历史出生队列效应”解释劳动力结构的剧烈波动。

------

## 2. 核心数学模型

模型由四个相互耦合的微分方程组成：

### A. 总人口动态方程 (Total Population)

总人口P的变化取决于年出生率b(t)与年死亡率d(t)的差值：


$$
\frac{dP}{dt} = [b(t) - d(t)] P
$$


其中，年出生率 b(t)由内生生育决策模型导出。

### B. 内生生育率决策 (Endogenous Fertility Rate)

参考 **文献 [1] (Xu & Pan, 2025)**，父母在子女数量n和质量（人力资本）之间进行权衡。

- 育儿成本函数：考虑房价 $HP$ 对生育的挤压效应：

  
  $$
  z(t) = z_{base} + \kappa_{cost} \cdot HP(t)
  $$
  
- 内生出生率：

  
  $$
  b(t) = \kappa_n \cdot \frac{\gamma(1 - \rho)}{z(t)(1 + \sigma_m)}
  $$
  

  (注：\kappa_n为量级修正系数，\gamma为利他系数，\rho为质量偏好。)

### C. 劳动力结构方程 (Labor Force Structure)

这是本模型的创新点，用于拟合 2010 年峰值、2011-2020 年陡降及 2020 年后走平的特征：
$$
\frac{ds}{dt} = \begin{cases}

0.395 \cdot b_{t-22} - \frac{\kappa_{out} \cdot (t-1995)^{2.2}}{300} \cdot s, & t < 2020 \\

(0.395 \cdot b_{t-22} - \kappa_{out} \cdot s) \cdot e^{-1.5(t-2020)}, & t \geq 2020

\end{cases}
$$


- **2011年前后达峰逻辑**：22 年前的出生潮（80年代回声潮）进入市场，带动 $s$ 上升。
- **2011-2020年陡降逻辑**：使用 $(t-1995)^{2.2}$ 非线性加速退休项，模拟 50 年代婴儿潮人口成规模退出劳动力市场。
- **2020年后走平逻辑**：利用指数衰减函数，模拟 60 年代初出生低谷导致的退休人数锐减。

### D. 经济增长方程 (Economic Growth)

采用改进的柯布-道格拉斯生产函数，考虑全要素生产率 (TFP) 随时间衰减：


$$
\frac{dY}{dt} = Y \left( A(t) + \alpha \frac{dL}{L} + \beta \frac{dh}{h} \right)
$$


其中：

- $L = P \cdot s$（有效劳动力总量）。
- $A(t) = \kappa_{tfp} \cdot e^{-\kappa_{decay}(t-2000)}$ （动态 TFP）。
- $h$ 为人力资本积累，受教育投入 $\text{edu}(t)$ 驱动。

------

## 3. 算法实现说明

### 损失函数 (Loss Function)

模型使用 加权均方百分比误差 (WMSPE)，确保人口（亿级）和 GDP（万亿级）在不同量级下都能精准拟合：


$$
Loss = 10 \cdot Err_{pop} + 15 \cdot Err_{s} + 5 \cdot Err_{gdp} + Penalty_{gdp}
$$


- **Penalty 项**：强制约束 2020 年后的 GDP 年化增长率不高于 5%，防止模型过度拟合历史增速。

### 优化器

采用 **Nelder-Mead 单纯形算法**。该算法不依赖梯度，适合处理具有开关逻辑（2020年分段）的非线性 ODE 系统参数搜索。

------

## 4. 如何使用

1. **数据准备**：确保工作目录下存在 `filled_result.xlsx`，包含 `Year`, `Population`, `Housing prices`, `Birth Rate 22 Years Ago` 等字段。
2. **环境依赖**：`pandas`, `numpy`, `scipy`, `matplotlib`。
3. **运行**：直接执行脚本，程序将输出三个核心指标的历史数据点（红色散点）与模型拟合曲线（实线）的对比图。