import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")  # 忽略潜在的警告，如平稳性问题


def perform_granger_causality_analysis_with_heatmap(max_lag=4, significance_level=0.05):
    """
    读取 SHAP 重要性，筛选非零特征，加载数据，执行格兰杰因果检验，并绘制热力图。

    Parameters:
    - max_lag: int, 检验的最大滞后阶数
    - significance_level: float, 判断显著性的 p 值阈值
    """
    print("\n" + "=" * 70)
    print("开始进行基于 SHAP 重要性特征的格兰杰因果关系检验与热力图绘制...")
    print("=" * 70)

    # 1. 读取 SHAP 特征重要性数据
    shap_importance_file = 'shap_feature_importance_test.xlsx'
    try:
        shap_df = pd.read_excel(shap_importance_file)
        print(f"成功读取 SHAP 特征重要性文件: {shap_importance_file}")
    except FileNotFoundError:
        print(f"错误: 找不到文件 {shap_importance_file}")
        return
    except Exception as e:
        print(f"读取文件 {shap_importance_file} 时发生错误: {e}")
        return

    # 2. 筛选 SHAP 重要性不为 0 的特征
    # 假设重要性列名为 'shap_importance'，特征名列名为 'feature'
    important_features = shap_df[shap_df['shap_importance'] != 0]['feature'].tolist()
    print(f"从 SHAP 分析中筛选出 {len(important_features)} 个重要特征:")
    print(important_features)

    # 3. 加载时间序列数据
    data_file = 'normalized_data_except_year.xlsx'  # 确保此文件存在于当前目录
    try:
        df_ts = pd.read_excel(data_file)
        print(f"成功读取时间序列数据文件: {data_file}")
    except FileNotFoundError:
        print(f"错误: 找不到文件 {data_file}")
        return
    except Exception as e:
        print(f"读取文件 {data_file} 时发生错误: {e}")
        return

    # 确保 Year 列是数值型（年份），如果需要的话
    # df_ts['Year'] = pd.to_datetime(df_ts['Year']).dt.year

    # 4. 确保包含 Birth Rate
    target_col = 'Birth Rate'
    if target_col not in df_ts.columns:
        print(f"警告: 数据文件中未找到 '{target_col}' 列。")
        # 尝试查找可能的变体
        possible_targets = [col for col in df_ts.columns if 'Birth' in col or 'birth' in col or 'Rate' in col]
        if possible_targets:
            print(f"可能的目标列候选: {possible_targets}")
            # 这里可以根据需要手动指定或让用户选择
            # target_col = possible_targets[0] # 示例：选择第一个
        else:
            print("未找到任何可能的出生率相关列。退出。")
            return
    else:
        print(f"确认目标变量 '{target_col}' 存在于数据中。")

    # 合并重要特征列表和目标变量
    variables_to_test = list(set(important_features + [target_col]))  # 使用 set 去重

    # 5. 检查所有需要的列是否都在数据中
    missing_cols = [col for col in variables_to_test if col not in df_ts.columns]
    if missing_cols:
        print(f"错误: 以下列在时间序列数据中不存在，无法进行检验: {missing_cols}")
        print(f"可用的列: {df_ts.columns.tolist()}")
        return

    # 6. 提取所需数据子集并处理缺失值
    subset_df = df_ts[variables_to_test].copy()
    print(f"用于格兰杰因果检验的变量: {variables_to_test}")
    print(f"原始数据形状: {subset_df.shape}")

    # 检查并处理缺失值
    if subset_df.isnull().any().any():
        print("警告: 检测到数据中有缺失值。正在进行删除缺失值操作 (dropna)。")
        subset_df_cleaned = subset_df.dropna()
        print(f"删除缺失值后，数据形状: {subset_df_cleaned.shape}")

        if len(subset_df_cleaned) < max_lag + 1:
            print(f"错误: 删除缺失值后，样本数量 {len(subset_df_cleaned)} 少于最大滞后阶数 {max_lag} + 1，无法进行检验。")
            return
        subset_df = subset_df_cleaned
    else:
        print("数据中无缺失值，无需处理。")

    # 7. 初始化存储 p 值的 DataFrame
    num_vars = len(variables_to_test)
    granger_p_matrix = pd.DataFrame(
        index=variables_to_test,
        columns=variables_to_test,
        dtype=float
    )

    print(f"开始执行格兰杰因果检验 (最大滞后阶数: {max_lag})...")

    # 8. 计算格兰杰因果关系 p 值矩阵
    for cause_var in variables_to_test:
        for effect_var in variables_to_test:
            if cause_var != effect_var:
                # 准备检验数据 (effect, cause)
                test_data = subset_df[[effect_var, cause_var]].values

                try:
                    # 执行格兰杰因果检验
                    gc_res = grangercausalitytests(test_data, maxlag=max_lag, verbose=False)

                    # 提取所有滞后阶数的 p 值，并选择最小的一个作为代表
                    p_values = [gc_res[lag][0]['ssr_ftest'][1] for lag in gc_res.keys()]
                    min_p_value = min(p_values)

                    granger_p_matrix.loc[effect_var, cause_var] = min_p_value

                    # 可选：打印进度
                    # print(f"  {cause_var} -> {effect_var}: p-value = {min_p_value:.6f}")

                except Exception as e:
                    print(f"  检验 '{cause_var}' -> '{effect_var}' 时出错: {e}")
                    granger_p_matrix.loc[effect_var, cause_var] = np.nan  # 或者设为 1.0

    # 9. 绘制热力图
    print("\n正在绘制格兰杰因果关系热力图...")
    plt.figure(figsize=(12, 10))

    # 创建一个掩码来隐藏对角线（自己不能 Granger cause 自己）
    mask = np.eye(num_vars, dtype=bool)

    sns.heatmap(
        granger_p_matrix.astype(float),  # 确保是数值型
        mask=mask,  # 应用掩码
        annot=True,
        fmt='.3f',  # 格式化 p 值显示
        cmap='RdBu',  # 使用红蓝反向色图，红色代表低 p 值（显著），蓝色代表高 p 值（不显著）
        center=significance_level,  # 将显著性水平设为中心
        square=True,  # 使热力图为正方形
        cbar_kws={'label': 'Granger Causality p-value'}
    )
    plt.title(f'Granger Causality Heatmap\n(Significant if p < {significance_level})', fontsize=16)
    plt.xlabel('Potential Cause Variable', fontsize=12)
    plt.ylabel('Effect Variable', fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('granger_causality_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 10. 保存 p 值矩阵
    output_file_p_matrix = 'granger_causality_p_value_matrix.xlsx'
    granger_p_matrix.to_excel(output_file_p_matrix)
    print(f"\n格兰杰因果关系 p 值矩阵已保存至: {output_file_p_matrix}")

    # 11. (可选) 创建显著性矩阵并保存
    sig_matrix = granger_p_matrix < significance_level
    sig_matrix = sig_matrix.replace({True: 'Yes', False: 'No'})
    output_file_sig_matrix = 'granger_causality_significance_matrix.xlsx'
    sig_matrix.to_excel(output_file_sig_matrix)
    print(f"格兰杰因果关系显著性矩阵已保存至: {output_file_sig_matrix}")

    print("\n格兰杰因果关系检验与热力图绘制完成！")


# --- 在主程序中调用 ---
if __name__ == "__main__":
    perform_granger_causality_analysis_with_heatmap(
        max_lag=4,  # 可以调整，通常不超过样本数的十分之一
        significance_level=0.05  # 保持常用的显著性水平
    )

    print("\n格兰杰因果分析流程已完成！")