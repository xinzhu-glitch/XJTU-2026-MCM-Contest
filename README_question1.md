# MCM 校赛 · 问题 B  
## 提升我国人口出生率的定量分析与建模（第一问）

### 项目简介
本项目针对 **美赛校赛 B 题** 中的**问题一**：

> *“请定量分析影响人口出生率的主要因素，给出提升人口出生率的政策建议。”*

基于中国历年统计年鉴数据，构建了一套 **“数据整合 → 缺失值填补 → 相关性分析 → 机器学习建模 → 可解释性分析”** 的完整建模流程，对我国人口出生率的主要影响因素进行系统性定量分析，并为后续政策建议提供数据支撑。

---

## 一、问题背景
近年来，我国出生率持续下降，总和生育率已显著低于人口代际更替水平。出生率变化受到经济发展水平、居民收入结构、教育成本、公共服务供给以及突发事件等多重因素影响，且变量之间存在显著相关性与非线性关系。

本研究的目标是：
- 从多维统计数据中识别**与出生率高度相关的关键因素**
- 构建**稳健的预测模型**刻画出生率变化机制
- 借助模型解释方法，为政策建议提供**定量依据**

---

## 二、总体技术路线

```text
原始统计年鉴数据
        ↓
多表按年份合并
        ↓
缺失值填补（线性插值 + 卡尔曼滤波）
        ↓
相关性分析
        ↓
LightGBM 回归建模
        ↓
SHAP 可解释性分析
        ↓
关键影响因素识别与政策启示
```

---

## 三、数据说明

### 1. 数据来源
- 中国统计年鉴（历年）

### 2. 数据组织结构
```
OriginalData/
├── data_raw_1.xlsx
├── data_raw_2.xlsx
├── ...
```

所有表格均包含 `Year` 列，用于跨表对齐合并。

---

## 四、缺失值处理方法

### 4.1 处理动机
统计年鉴中部分指标存在：
- 较早年份系统性缺失
- 个别年份的零散缺失  

若直接删除样本，将显著降低时间序列长度并影响建模稳定性。

### 4.2 方法设计
采用**两阶段缺失值填补策略**：

#### （1）线性插值
- 对时间序列中连续缺失区间进行线性插值
- 保证长期趋势的平滑性与可解释性

#### （2）卡尔曼滤波补全
- 对线性插值后仍存在的零散缺失点
- 构建一维状态空间模型进行平滑估计

该方法在保持原始趋势结构的同时，避免了过度拟合。

---

## 五、相关性分析

### 分析目标
- 定量衡量各自变量与出生率之间的线性相关程度
- 初步筛选潜在关键影响因素

### 方法说明
- 剔除非数值型变量及常数列
- 计算 Pearson 相关系数
- 按相关系数绝对值大小排序输出

### 输出结果
- `correlations_with_target.xlsx`  
  包含所有候选变量与出生率的相关性排名

---

## 六、LightGBM 出生率回归模型

### 6.1 模型选择理由
- 适用于 **小样本、多特征** 场景
- 能自动捕捉非线性关系与变量交互效应
- 对共线性不敏感，适合社会经济统计数据

### 6.2 数据划分方式
- 按年份顺序划分数据集：
  - 前 85% 年份：训练集
  - 后 15% 年份：验证集  
- 避免时间信息泄露，符合时间序列建模逻辑

### 6.3 参数搜索与优化
采用手动网格搜索，对以下关键参数进行组合优化：
- `num_leaves`
- `max_depth`
- `learning_rate`
- `min_child_samples`
- `min_gain_to_split`

以 **验证集 RMSE 最小** 作为最优模型选择标准。

### 6.4 模型评估指标
- RMSE（均方根误差）
- MAE（平均绝对误差）
- R²（决定系数）

---

## 七、特征重要性分析

### 7.1 LightGBM 特征重要性
- 基于 **Gain** 指标计算特征贡献
- 输出特征重要性排序表：
  - `feature_importance.xlsx`
- 同时生成可视化结果：
  - `feature_importance.png`

---

## 八、SHAP 模型可解释性分析

### 8.1 分析目的
在保证预测性能的同时，提高模型的可解释性，回答：
- 哪些因素在推动出生率变化？
- 不同变量的正负影响方向及强度如何？

### 8.2 分析内容
- SHAP Summary Plot（整体贡献分布）
- SHAP Feature Importance
- 单样本 Force Plot
- 瀑布图（Waterfall Plot）
- 特征依赖图（Dependence Plot）
- 特征交互效应分析

### 8.3 输出文件
- `shap_summary_*.png`
- `shap_feature_importance_*.xlsx`
- `shap_values_detailed_*.xlsx`

## 九、格兰杰因果检验

### 9.1 分析目的

- **验证政策影响**: 如果某个经济指标（如人均 GDP、教育支出）被发现是“出生率”的格兰杰原因，这可能意味着该指标的变化可以预测未来的出生率变化，为政策制定提供更强的依据。
- **深入模型洞察**: 结合已经完成的 LightGBM 和 SHAP 分析，格兰杰因果检验可以作为一个独立的验证步骤，确认或质疑模型识别出的重要特征是否具有时间序列上的预测性。

### 9.2 分析内容

- 对所有自变量进行和因变量之间的格兰杰因果检验，p值小于0.05认为显著

### 9.3 输出文件

- `granger_causality_summary.xlsx`：主要结论，告诉你哪些变量在哪个滞后阶数下被认为是“出生率”的格兰杰原因。
- `granger_causality_detailed_results.xlsx`：完整的检验细节。

## 十、OAT灵敏度分析

### 10.1 分析目的

- **一次只改变一个输入特征的值**（增加或减少一个小的量），观察模型输出（预测值）是如何变化的。通过测量输出变化的幅度，我们可以判断这个特征对模型预测的重要性。

### 10.2 分析内容

- 对测试集上的4年，每一年每一个特征进行10%的扰动，计算最后的平均绝对值灵敏度得出特征重要性。

### 10.3 输出文件

- `oat_feature_importance_by_sensitivity.png`:按灵敏度排序的特征柱状图
- `oat_feature_importance_by_sensitivity.xlsx`:按灵敏度排序的特征重要性数据
- `oat_sensitivity_analysis_detailed_results.xlsx`:OAT过程数据



---

## 九、主要输出文件说明

| 文件名 | 说明 |
|------|------|
| merged_raw_data.xlsx | 原始多表合并数据 |
| filled_result.xlsx | 缺失值填补后数据 |
| correlations_with_target.xlsx | 自变量与因变量间相关性分析结果 |
| feature_importance.xlsx | 特征重要性排序 |
| feature_importance.png | 特征重要性柱状图 |
| grid_search_results.xlsx | 参数搜索记录 |
| birth_rate_predictions_table.xlsx | 出生率实际与预测数值 |
| birth_rate_predictions.png | 出生率实际与预测对比图 |
| oat_model_and_data.pkl | 构建的模型信息 |
| shap_dependence_test/train_*.png | SHAP 特征依赖图 |
| shap_feature_importance_*.png | SHAP特征重要性柱状图 |
| shap_feature_importance_*.xlsx | SHAP特征重要性数据 |
| shap_force_*.png | SHAP力解释图 |
| shap_interaction_summary_*.png | SHAP交互特征效应图 |
| shap_summary_*.png | SHAP摘要图 |
| shap_values_detailed_*.xlsx | SHAP值数据 |
| shap_waterfall_*_sample0/1 | SHAP瀑布图（2021/2022） |
| granger_causality_significance_matrix.xlsx | 格兰杰因果检验显著性矩阵 |
| granger_causality_p_value_matrix.xlsx | 格兰杰因果检验p值矩阵 |
| granger_causality_heatmap.png | 格兰杰因果检验p值热力图 |
| oat_feature_importance_by_sensitivity.png | 灵敏度排序的特征柱状图 |
| oat_feature_importance_by_sensitivity.xlsx | 灵敏度排序的特征重要性数据 |
| oat_sensitivity_analysis_detailed_results.xlsx | OAT过程数据表 |
| all_hyperparameters_3d.png | 不同超参数组合性能3d点图 |

---

## 十、运行说明

```bash
python first_question.py
python granger_causality_analysis.py
python rubustness.py
```

运行前请确保已正确配置：
- `OriginalData/` 数据路径，文件夹内存放原始数据data_raw_x
- 同目录下需存放`filled_result_renamed.xlsx`用于后续分析，与`filled_result`区别在于特征名称全部改为缩写

```
python ablation.py
```

运行前请确保已正确配置：

- `oat_model_and_data.pkl` 文件，文件内存放模型数据
