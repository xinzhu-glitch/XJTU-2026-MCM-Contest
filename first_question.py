import os
import pandas as pd
from pykalman import KalmanFilter
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import lightgbm as lgb
import shap
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle



def linear_kalman_fill(df, year_col='Year'):
    df = df.copy()
    # 时间列标准化
    df[year_col] = pd.to_datetime(df[year_col], format='%Y')
    years = df[year_col]
    for col in df.columns:
        if col == year_col:
            continue
        series = df[col]
        # ========= 一、线性插值 =========
        # 可以直接用 pandas 的 interpolate，按年份顺序线性插值
        df[col] = series.interpolate(method='linear', limit_direction='both')
        # ========= 二、卡尔曼：补剩余零散缺失（如果线性插值仍有 NaN） =========
        series_after = df[col]
        if series_after.isna().sum() > 0:
            y = series_after.values.astype(float)
            y_masked = np.ma.array(y, mask=np.isnan(y))
            kf = KalmanFilter(
                transition_matrices=[1],
                observation_matrices=[1],
                initial_state_mean=0,
                initial_state_covariance=1,
                transition_covariance=0.01,
                observation_covariance=0.1
            )
            state_means, _ = kf.smooth(y_masked)
            fill_mask = series_after.isna()
            df.loc[fill_mask, col] = state_means[fill_mask, 0]
    return df


def perform_correlation_and_collinearity_analysis(df, target_column='Birth Rate'):
    # 1. 数据预处理：排除前三列 ('Year', 'Favorable events', 'Major natural disasters')
    columns_to_analyze = df.columns[3:]  # 从第四列开始的所有列

    print(f"分析的列数: {len(columns_to_analyze)}")
    print(f"分析的列: {list(columns_to_analyze)}")

    # 检查目标列是否存在
    if target_column not in columns_to_analyze:
        # 尝试查找正确的列名（可能有空格差异）
        possible_targets = [col for col in columns_to_analyze if 'Birth' in col or 'birth' in col]
        if possible_targets:
            target_column = possible_targets[0]
            print(f"自动识别目标列为: '{target_column}'")
        else:
            print(f"错误: 指定的因变量 '{target_column}' 不在分析列中。")
            print("可用的列:", list(columns_to_analyze))
            return

    # 2. 分离自变量和因变量
    # 自变量：所有分析列中除了目标列
    feature_cols = [col for col in columns_to_analyze if col != target_column]

    print(f"\n自变量数量: {len(feature_cols)}")
    print(f"因变量: '{target_column}'")

    # 只选择数值型数据
    numeric_features = df[feature_cols].select_dtypes(include=[np.number])
    target_series = df[target_column]

    # 移除常数列（标准差为0）
    non_zero_std = numeric_features.std() != 0
    features_df = numeric_features.loc[:, non_zero_std]

    print(f"处理后的自变量数量（移除常数列后）: {features_df.shape[1]}")
    print(f"样本数量: {features_df.shape[0]}")

    if features_df.empty:
        print("错误: 没有可用的数值型自变量进行分析")
        return

    print("\n" + "=" * 70)
    print("第一部分：因变量与自变量的相关性分析")
    print("=" * 70)

    # 计算每个自变量与因变量的相关系数
    correlations_with_target = {}
    for col in features_df.columns:
        corr_value = features_df[col].corr(target_series)
        correlations_with_target[col] = corr_value

    # 创建相关系数DataFrame并排序
    corr_df = pd.DataFrame.from_dict(correlations_with_target,
                                     orient='index',
                                     columns=[f'Correlation with {target_column}'])
    corr_df = corr_df.sort_values(f'Correlation with {target_column}',
                                  key=abs,  # 按绝对值排序
                                  ascending=False)

    # 保存结果
    corr_df.to_excel('correlations_with_target.xlsx')
    print("\n因变量与自变量的相关性分析结果:")
    print(corr_df.to_string())
    print(f"\n结果已保存至 'correlations_with_target.xlsx'")

    print("\n" + "=" * 70)
    print("Part 2: Plotting Correlation Bar Chart (All Variables)")
    print("=" * 70)

    # 根据变量数量动态调整图表大小
    n_vars = len(corr_df)
    # 计算宽度，确保每个变量都有足够的空间
    base_width = max(12, n_vars * 0.5)  # 每个变量至少0.5英寸的宽度
    base_height = 10  # 固定高度

    # 创建图表
    fig, ax = plt.subplots(figsize=(base_width, base_height))

    # 为正值和负值设置不同颜色
    colors = ['#FFCCCB' if x < 0 else '#ADD8E6' for x in corr_df.iloc[:, 0]]

    # 创建垂直条形图
    x_positions = np.arange(n_vars)
    bars = ax.bar(x_positions, corr_df.iloc[:, 0], color=colors, width=0.6)


    # 设置X轴标签
    ax.set_xticks(x_positions)
    # 截断过长的变量名，但确保所有变量都显示
    max_label_length = 30  # 最大显示长度
    display_labels = []
    for label in corr_df.index:
        if len(label) > max_label_length:
            display_labels.append(label[:max_label_length] + '...')
        else:
            display_labels.append(label)
    ax.set_xticklabels(display_labels, rotation=45, ha='right', fontsize=10)

    # 添加相关系数值标签
    for i, (bar, value) in enumerate(zip(bars, corr_df.iloc[:, 0])):
        # 根据正负值决定标签位置
        height = bar.get_height()
        if height >= 0:
            # 正数标签放在柱子顶部上方
            y_pos = height + 0.01 * abs(height)
            va = 'bottom'
        else:
            # 负数标签放在柱子底部下方
            y_pos = height - 0.01 * abs(height)
            va = 'top'

        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                f'{value:.3f}',
                ha='center', va=va,
                fontsize=8,
                color='black',
                rotation=0)

    # 设置Y轴
    ax.set_ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
    ax.set_title(f'Correlation of All Independent Variables with "{target_column}" ',
                 fontsize=14, fontweight='bold')
    ax.set_yticks([-1.0, -0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # 添加网格线
    ax.grid(axis='y', alpha=0.3, linestyle='--')


    # 调整布局，确保所有标签都可见
    plt.tight_layout()

    # 保存图表
    plt.savefig('correlation_with_target.png', dpi=300, bbox_inches='tight')

    print(f"Vertical correlation bar chart with all variables saved to:")
    print(f"  - 'correlation_with_target_all_variables_vertical.png'")

    # 显示图表
    plt.show()


def lightgbm_birth_rate_analysis(df, target_column='Birth Rate'):
    """
    使用LightGBM模型分析出生率影响因素 - 简化版本（带自动网格搜索）
    """
    print("\n" + "=" * 70)
    print("LightGBM模型分析 - 出生率影响因素（带自动网格搜索）")
    print("=" * 70)

    # 1. 数据检查
    print(f"总样本数: {len(df)}")
    print(f"特征数量: {len(df.columns) - 2}")

    # 2. 准备数据
    exclude_cols = ['Year']
    X = df.drop(columns=[target_column] + exclude_cols)
    y = df[target_column]

    # 只选择数值型列
    X = X.select_dtypes(include=[np.number])


    # 4. 划分训练集和验证集（85%训练，15%验证）
    split_idx = int(len(X) * 0.85)
    X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

    # 创建LightGBM数据集
    train_data = lgb.Dataset(X_train, label=y_train)
    test_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    print(f"\n数据划分:")
    print(f"训练集: {len(X_train)}个样本 ({df['Year'].iloc[:split_idx].min()}-{df['Year'].iloc[:split_idx].max()})")
    print(f"验证集: {len(X_val)}个样本 ({df['Year'].iloc[split_idx:].min()}-{df['Year'].iloc[split_idx:].max()})")

    # 5. 手动网格搜索
    print("\n开始手动网格搜索...")

    # 定义参数网格
    # param_grid = {
    #     'num_leaves': [3, 4, 5],  # 叶子节点数
    #     'max_depth': [2, 3,4],  # 树的最大深度
    #     'learning_rate': [1.19,1.205, 1.215],  # 学习率
    #     'min_child_samples': [3, 4, 5],  # 最小子样本数
    #     'min_gain_to_split': [0.035,0.045, 0.055]
    # }
    param_grid = {
        'num_leaves': [2,3],  # 叶子节点数
        'max_depth': [2,3,4],  # 树的最大深度
        'learning_rate': [1.5,1.55,1.6,1.65,1.7],  # 学习率
        'min_child_samples': [4],  # 最小子样本数
        'min_gain_to_split': [0.025,0.035,0.045,0.055,0.065],
    }

    import itertools

    # 生成所有参数组合
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    param_combinations = list(itertools.product(*param_values))

    print(f"参数组合总数: {len(param_combinations)}")

    best_val_rmse = float('inf')
    best_params = {}
    best_model = None
    search_results = []

    # 遍历所有参数组合
    for i, param_values in enumerate(param_combinations):
        # 创建参数字典
        params = dict(zip(param_names, param_values))

        # 添加固定参数
        full_params = {
            'objective': 'regression',
            'metric': ['rmse', 'mae'],
            'boosting_type': 'gbdt',
            'feature_fraction': 0.7,
            'bagging_fraction': 0.6,
            'bagging_freq': 1,
            'min_data_in_leaf': 4,
            'lambda_l1': 0.3,  # 增加L1正则化
            'lambda_l2': 0.2,  # 增加L2正则化
            'verbosity': -1,
            'random_state': 42,
            'n_jobs': -1
        }
        full_params.update(params)


        # 训练模型，使用早停法防止过拟合
        model = lgb.train(
            full_params,
            train_data,
            valid_sets=[test_data],
            num_boost_round=1000,
            callbacks=[lgb.early_stopping(50)]
        )

        # 在训练集和验证集上评估
        y_pred_train = model.predict(X_train)
        y_pred_val = model.predict(X_val)

        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
        train_r2 = r2_score(y_train, y_pred_train)
        val_r2 = r2_score(y_val, y_pred_val)

        # 记录结果
        result = {
            'params': params.copy(),
            'train_rmse': train_rmse,
            'train_r2': train_r2,
            'val_rmse': val_rmse,
            'val_r2': val_r2,
            'gap_rmse': train_rmse - val_rmse,  # 正数表示过拟合，负数表示欠拟合
            'gap_r2': train_r2 - val_r2  # 正数表示过拟合，负数表示欠拟合
        }
        search_results.append(result)

        # 更新最佳参数（基于验证集RMSE）
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_params = params.copy()
            best_model = model


    # 6. 输出最佳参数
    print(f"\n最佳参数: {best_params}")
    print(f"验证集最佳RMSE: {best_val_rmse:.4f}")

    # 7. 使用最佳参数在训练集上重新训练
    print("\n使用最佳参数在完整训练集上重新训练...")

    final_params = {
        'objective': 'regression',
        'metric': ['rmse', 'mae'],
        'boosting_type': 'gbdt',
        'feature_fraction': 0.7,
        'bagging_fraction': 0.6,
        'bagging_freq': 1,
        'min_data_in_leaf': 4,
        'lambda_l1': 0.3,  # 增加L1正则化
        'lambda_l2': 0.2,  # 增加L2正则化
        'verbosity': -1,
        'random_state': 42,
        'n_jobs': -1
    }
    final_params.update(best_params)

    # 训练模型，使用早停法防止过拟合
    final_model = lgb.train(
        final_params,
        train_data,
        valid_sets=[test_data],
        num_boost_round=1000,
        callbacks=[lgb.early_stopping(50)]
    )

    # 8. 在验证集上评估最终模型
    print("\n最终模型评估结果:")
    y_pred_val = final_model.predict(X_val)

    def calculate_metrics(y_true, y_pred, name):
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        print(f"\n{name}:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  R²: {r2:.4f}")

        return rmse, mae, r2

    train_metrics = calculate_metrics(y_val, y_pred_val, "验证集")

    # 5. 特征重要性分析
    print("\n" + "=" * 70)
    print("特征重要性分析")
    print("=" * 70)

    # 获取特征重要性（按增益）
    feature_importance = pd.DataFrame({
        'feature': final_model.feature_name(),
        'importance': final_model.feature_importance(importance_type='gain')
    })

    # 按重要性排序
    feature_importance = feature_importance.sort_values('importance', ascending=False)

    # 保存特征重要性结果
    feature_importance.to_excel('feature_importance.xlsx', index=False)

    print("特征重要性排名（前15名）:")
    print(feature_importance.head(15).to_string())

    # 6. 可视化特征重要性
    plt.figure(figsize=(12, 8))
    top_n = min(15, len(feature_importance))
    sns.barplot(x='importance', y='feature',
                data=feature_importance.head(top_n))
    plt.title('Top Feature Importance for Birth Rate Prediction', fontsize=16)
    plt.xlabel('Feature Importance (Gain)')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 7. 绘制实际vs预测值对比图
    plt.figure(figsize=(12, 6))

    # 创建年份索引用于x轴
    years_train = df['Year'].iloc[:split_idx]
    years_test = df['Year'].iloc[split_idx:]

    plt.plot(years_train, y_train, 'b-', label='Actual (Train)', linewidth=2)
    plt.plot(years_train, y_pred_train, 'b--', label='Predicted (Train)', alpha=0.7)
    plt.plot(years_test, y_val, 'r-', label='Actual (Test)', linewidth=2)
    plt.plot(years_test, y_pred_val, 'r--', label='Predicted (Test)', alpha=0.7)

    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Birth Rate', fontsize=12)
    plt.title('Actual vs Predicted Birth Rate (LightGBM)', fontsize=16)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('birth_rate_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()


    # 合并所有数据
    years_all = np.concatenate([years_train.values, years_test.values])
    actual_all = np.concatenate([y_train, y_val])
    predicted_all = np.concatenate([y_pred_train, y_pred_val])

    # 创建数据表格
    result_df = pd.DataFrame({
        'Year': years_all,
        'Actual': actual_all,
        'Predicted': predicted_all
    })

    # 也可以保存为Excel文件（可选）
    result_df.to_excel('birth_rate_predictions_table.xlsx', index=False)



    # 12. 保存网格搜索结果

    search_df = pd.DataFrame(search_results)
    search_df = search_df.sort_values('val_rmse')
    search_df.to_excel('grid_search_results.xlsx', index=False)

    print(f"\n网格搜索结果已保存至 'grid_search_results.xlsx'")
    print("\n前5个最佳参数组合:")
    for i, row in search_df.head(5).iterrows():
        print(f"\n第{i + 1}名 - 验证集RMSE: {row['val_rmse']:.4f}, R²: {row['val_r2']:.4f}")
        print(f"训练集RMSE: {row['train_rmse']:.4f}, R²: {row['train_r2']:.4f}")
        print(f"RMSE差距: {row['gap_rmse']:.4f}, R²差距: {row['gap_r2']:.4f}")
        print("参数组合:")
        for key, value in row['params'].items():
            print(f"  {key}: {value}")

    # 13. 简单模型诊断

    # 获取最佳参数组合的结果
    best_result = search_df.iloc[0]

    # 检查是否过拟合
    if best_result['gap_r2'] > 0.3:
        print("警告: 可能存在过拟合 (R²差距 > 0.3)")
    elif best_result['gap_r2'] < -0.3:
        print("警告: 可能存在欠拟合 (验证集R² > 训练集R² + 0.3)")
    else:
        print("模型拟合情况: 可接受")

    return final_model, feature_importance, train_metrics, X_train,X_val,y_val


def shap_model_analysis(model, X_train, X_val, feature_names):
    """
    使用SHAP进行模型可解释性分析

    参数:
    model: 训练好的LightGBM模型
    X_train: 训练集特征
    X_val: 验证集特征
    feature_names: 特征名称列表
    """
    print("\n" + "=" * 70)
    print("SHAP模型可解释性分析")
    print("=" * 70)

    # 1. 创建SHAP解释器
    print("创建SHAP解释器...")
    explainer = shap.TreeExplainer(model)

    # 定义函数，用于对指定数据集进行SHAP分析
    def analyze_dataset(X_data, dataset_name, dataset_prefix,explainer):
        print(f"\n分析{dataset_name}...")

        # 计算SHAP值
        shap_values = explainer.shap_values(X_data)

        # 1. SHAP摘要图
        print(f"\n1. {dataset_name}SHAP摘要图")
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_data, feature_names=feature_names, show=False)
        plt.title(f'shap_summary_{dataset_prefix}', fontsize=16)
        plt.tight_layout()
        plt.savefig(f'shap_summary_{dataset_prefix}.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 2. SHAP条形图（特征重要性）
        print(f"\n2. {dataset_name}SHAP特征重要性")
        shap_importance = np.abs(shap_values).mean(axis=0)
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': shap_importance
        })
        importance_df = importance_df.sort_values('importance', ascending=False)

        plt.figure(figsize=(12, 8))
        bars = plt.bar(range(len(importance_df)), importance_df['importance'])
        plt.xticks(range(len(importance_df)), importance_df['feature'], rotation=45, ha='right')
        plt.ylim(0, 0.8)
        plt.xlabel('feature')
        plt.ylabel('mean_shap')
        plt.title(f'shap_feature_importance_{dataset_prefix}')
        plt.tight_layout()

        for i, (bar, val) in enumerate(zip(bars, importance_df['importance'])):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=9)

        plt.savefig(f'shap_feature_importance_{dataset_prefix}.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 3. 单个样本的SHAP力解释图
        print(f"\n3. {dataset_name}单样本SHAP力解释图")

        fig=shap.force_plot(
            explainer.expected_value,
            shap_values[0],
            # X_data.iloc[0],
            feature_names=feature_names,
            matplotlib=True,
            show=False
        )
        fig.suptitle(f'shap_force_{dataset_prefix}', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'shap_force_{dataset_prefix}.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 4. 瀑布图（前两个样本）
        print(f"\n4. {dataset_name}SHAP瀑布图（前两个样本）")

        # 第一个样本的瀑布图
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[0],
                base_values=explainer.expected_value,
                data=None,
                feature_names=feature_names
            ),
            show=False
        )
        plt.title(f'shap_waterfall_{dataset_prefix}_sample0', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'shap_waterfall_{dataset_prefix}_sample0.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'shap_waterfall_{dataset_prefix}_sample0.pdf')
        plt.show()

        # 第二个样本的瀑布图（如果存在）
        if len(X_data) > 1:
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[1],
                    base_values=explainer.expected_value,
                    data=None,
                    feature_names=feature_names
                ),
                show=False
            )
            plt.title(f'shap_waterfall_{dataset_prefix}_sample1', fontsize=12)
            plt.tight_layout()
            plt.savefig(f'shap_waterfall_{dataset_prefix}_sample1.png', dpi=300, bbox_inches='tight')
            plt.show()

        # 5. 依赖图（对最重要的特征）
        print(f"\n5. {dataset_name}SHAP依赖图（最重要的5个特征）")

        # 计算平均绝对SHAP值作为特征重要性
        shap_importance_df = pd.DataFrame({
            'feature': feature_names,
            'shap_importance': np.abs(shap_values).mean(axis=0)
        }).sort_values('shap_importance', ascending=False)

        # 保存SHAP重要性
        shap_importance_df.to_excel(f'shap_feature_importance_{dataset_prefix}.xlsx', index=False)

        # 绘制前5个最重要特征的依赖图
        top_features = shap_importance_df.head(5)['feature'].values

        for i, feature in enumerate(top_features):
            shap.dependence_plot(
                feature,
                shap_values,
                X_data,
                feature_names=feature_names,
                show=False
            )
            plt.title(f'shap_dependence_{dataset_prefix}_{feature}', fontsize=14)
            plt.tight_layout()
            plt.savefig(f'shap_dependence_{dataset_prefix}_{feature}.png', dpi=300, bbox_inches='tight')
            plt.show()

        # 6. 交互作用分析（可选，计算量大）
        print(f"\n6. {dataset_name}SHAP交互值分析（计算前3个最重要特征的交互作用）")
        try:
            # 计算交互值（计算量大，只计算前3个特征）
            shap_interaction_values = explainer.shap_interaction_values(X_data)

            # 绘制交互热图
            plt.figure(figsize=(12, 10))
            shap.summary_plot(
                shap_interaction_values,
                X_data,
                feature_names=feature_names,
                max_display=10,
                plot_type='compact_dot',
                show=False
            )
            plt.title(f'shap_interaction_summary_{dataset_prefix}', fontsize=16)
            plt.tight_layout()
            plt.savefig(f'shap_interaction_summary_{dataset_prefix}.png', dpi=300, bbox_inches='tight')
            plt.show()
        except Exception as e:
            print(f"{dataset_name}交互值计算失败（可能是计算资源不足）: {e}")
            print("可以尝试减少特征数量或样本数量")

        # 7. 保存详细的SHAP值数据
        print(f"\n保存{dataset_name}SHAP值数据...")
        shap_df = pd.DataFrame(
            shap_values,
            columns=[f'SHAP_{col}' for col in feature_names],
            index=X_data.index
        )

        # 合并特征值和SHAP值
        combined_df = pd.concat([
            X_data.reset_index(drop=True),
            shap_df.reset_index(drop=True)
        ], axis=1)

        combined_df.to_excel(f'shap_values_detailed_{dataset_prefix}.xlsx', index=False)
        print(f"{dataset_name}SHAP值已保存至 'shap_values_detailed_{dataset_prefix}.xlsx'")

        return shap_importance_df, shap_values

    # 对训练集进行分析
    train_shap_importance, train_shap_values = analyze_dataset(X_train, "训练集", "train",explainer)

    # 对验证集进行分析
    test_shap_importance, test_shap_values = analyze_dataset(X_val, "验证集", "test",explainer)

    # 11. 输出总结报告
    print("\n" + "=" * 70)
    print("SHAP分析总结报告")
    print("=" * 70)

    print(f"\n1. 模型基准值（expected_value）: {explainer.expected_value:.4f}")
    print("   这是模型在所有样本上的平均预测值")

    print(f"\n2. 训练集最重要的5个特征（按SHAP重要性排序）:")
    for idx, row in train_shap_importance.head().iterrows():
        print(f"   {row['feature']}: {row['shap_importance']:.4f}")

    print(f"\n3. 验证集最重要的5个特征（按SHAP重要性排序）:")
    for idx, row in test_shap_importance.head().iterrows():
        print(f"   {row['feature']}: {row['shap_importance']:.4f}")

    print(f"\n4. 训练集平均绝对SHAP值: {np.abs(train_shap_values).mean():.4f}")
    print(f"   验证集平均绝对SHAP值: {np.abs(test_shap_values).mean():.4f}")
    print("   这个值越大，说明模型对特征的依赖越强")

    print(f"\n5. 训练集样本数: {len(X_train)}")
    print(f"   验证集样本数: {len(X_val)}")
    print(f"   特征数: {len(feature_names)}")

    print("\n6. 分析文件已保存:")
    print("   训练集文件:")
    print("   - shap_summary_train.png: 训练集SHAP摘要图")
    print("   - shap_feature_importance_train.png: 训练集SHAP特征重要性图")
    print("   - shap_force_train_sample0.png: 训练集单样本力解释图")
    print("   - shap_waterfall_train_sample*.png: 训练集瀑布图")
    print("   - shap_dependence_train_*.png: 训练集依赖图")
    print("   - shap_values_detailed_train.xlsx: 训练集详细的SHAP值数据")
    print("   - shap_feature_importance_train.xlsx: 训练集SHAP特征重要性数据")

    print("\n   验证集文件:")
    print("   - shap_summary_test.png: 验证集SHAP摘要图")
    print("   - shap_feature_importance_test.png: 验证集SHAP特征重要性图")
    print("   - shap_force_test_sample0.png: 验证集单样本力解释图")
    print("   - shap_waterfall_test_sample*.png: 验证集瀑布图")
    print("   - shap_dependence_test_*.png: 验证集依赖图")
    print("   - shap_values_detailed_test.xlsx: 验证集详细的SHAP值数据")
    print("   - shap_feature_importance_test.xlsx: 验证集SHAP特征重要性数据")

    return train_shap_importance, train_shap_values, explainer



if __name__ == "__main__":
    # =========================
    # 1. 路径配置
    # =========================
    DATA_DIR = "OriginalData"
    OUTPUT_FILE = "merged_raw_data.xlsx"

    # =========================
    # 2. 读取所有原始表格
    # =========================
    files = sorted([
        f for f in os.listdir(DATA_DIR)
        if f.startswith("data_raw_") and f.endswith((".xls", ".xlsx"))
    ])
    if len(files) == 0:
        raise FileNotFoundError("OriginalData 文件夹中未找到 data_raw_x 表格")

    df_all = None
    # =========================
    # 3. 逐表合并
    # =========================
    for file in files:
        path = os.path.join(DATA_DIR, file)
        df = pd.read_excel(path, nrows=25)
        if 'Year' not in df.columns:
            raise ValueError(f"{file} 中未找到 'Year' 列")
        if df_all is None:
            df_all = df
        else:
            df_all = pd.merge(df_all, df, on='Year', how='outer')

    # =========================
    # 4. 保存合并结果
    # =========================
    df_all.to_excel(OUTPUT_FILE, index=False)
    print("合并完成，输出文件：", OUTPUT_FILE)

    # =========================
    # 5. 缺失值补全
    # =========================
    df_filled = linear_kalman_fill(df_all, year_col='Year')
    df_filled.to_excel("filled_result.xlsx", index=False)
    print("缺失值填补完成，输出文件：filled_result.xlsx")

    # =========================
    # 6. 相关性分析与共线性分析
    # =========================
    print("\n开始进行相关性分析和共线性分析...")
    # 读取填充后的数据进行分析
    df_for_analysis = pd.read_excel("filled_result_renamed.xlsx")

    # 确保Year列是数值型（年份）
    df_for_analysis['Year'] = pd.to_datetime(df_for_analysis['Year']).dt.year

    # 执行相关性分析
    perform_correlation_and_collinearity_analysis(
        df_for_analysis,
        target_column='Birth Rate'
    )

    #=======================
    #归一化数据
    #=======================

    from sklearn.preprocessing import StandardScaler

    # 保存年份列
    year_values = df_for_analysis['Year']

    # 归一化其他列
    scaler = StandardScaler()

    # 创建副本并明确转换为浮点类型
    df_normalized = df_for_analysis.copy()
    normalized_data = scaler.fit_transform(df_for_analysis.iloc[:, 1:])

    # 明确转换为浮点类型
    for i, col in enumerate(df_for_analysis.columns[1:]):
        df_normalized[col] = normalized_data[:, i].astype(float)

    # 确保年份列保持原始值
    df_normalized['Year'] = year_values

    # 保存为Excel文件
    df_normalized.to_excel('normalized_data_except_year.xlsx', index=False)
    print("归一化数据（年份列保持不变）已保存为 'normalized_data_except_year.xlsx'")

    # 更新原始变量
    df_for_analysis = df_normalized

    # =========================
    # 7. LightGBM模型分析
    # =========================
    print("\n" + "=" * 70)
    print("开始LightGBM模型分析...")
    print("=" * 70)

    # 执行LightGBM分析
    model, feature_importance, train_metrics, X_train,X_val,y_val= lightgbm_birth_rate_analysis(
        df_for_analysis,
        target_column='Birth Rate'
    )
    # =========================
    # 8. SHAP模型可解释性分析
    # =========================
    print("\n" + "=" * 70)
    print("开始SHAP模型可解释性分析...")
    print("=" * 70)

    # 准备特征名称
    feature_names = X_train.columns.tolist()

    # 执行SHAP分析（现在传入训练集和验证集）
    shap_importance, shap_values, explainer = shap_model_analysis(
        model=model,
        X_train=X_train,  # 传入训练集
        X_val=X_val,  # 传入验证集
        feature_names=feature_names
    )

    print("\nSHAP分析完成！")

    # data_to_save = {
    #     'model': model,
    #     'X_train': X_train,
    #     'X_test': X_val,
    #     'y_test':y_val,
    #     'feature_names': feature_names
    # }
    #
    # with open('oat_model_and_data.pkl', 'wb') as f:
    #     pickle.dump(data_to_save, f)
