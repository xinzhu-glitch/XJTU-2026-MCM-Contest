import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import pickle  # 导入 pickle 模块用于加载数据
from sklearn.metrics import mean_squared_error, r2_score  # 导入评估指标


def perform_ablation_study(model, X_train, X_test, y_test, feature_names, baseline_indices=None):
    """
    Perform an Ablation Study on a trained model.

    This function evaluates the importance of each feature by measuring how much the model's
    performance drops when that feature is removed (set to zero or its mean) from the dataset.

    Parameters:
    - model: Trained LightGBM model object.
    - X_train: Training features (pandas DataFrame or numpy array).
    - X_test: Testing features (pandas DataFrame or numpy array).
    - y_test: True labels for the test set.
    - feature_names: List of feature names corresponding to the columns of X_train/X_test.
    - baseline_indices: List of indices from X_test to use for ablation study.
                        If None, defaults to the first 5 samples from X_test.
    """
    print("\n" + "=" * 70)
    print("开始进行消融实验 (Ablation Study)...")
    print("=" * 70)

    # 1. Prepare data
    if baseline_indices is None:
        baseline_indices = list(range(min(5, len(X_test))))

    if isinstance(X_train, pd.DataFrame):
        X_train_vals = X_train.values
        feature_names_from_df_train = X_train.columns.tolist()
    else:
        X_train_vals = X_train
        feature_names_from_df_train = feature_names

    if isinstance(X_test, pd.DataFrame):
        X_test_vals = X_test.values
        feature_names_from_df_test = X_test.columns.tolist()
    else:
        X_test_vals = X_test
        feature_names_from_df_test = feature_names

    # Check feature names consistency
    if feature_names != feature_names_from_df_train or feature_names != feature_names_from_df_test:
        print(f"警告: 输入的 feature_names 与 X_train 或 X_test 列名不匹配。将使用 X_test 的列名。")
        feature_names = feature_names_from_df_test

    # Use the specified baseline indices
    X_baseline = X_test_vals[baseline_indices]
    y_baseline = y_test.iloc[baseline_indices] if hasattr(y_test, 'iloc') else y_test[baseline_indices]

    num_features = X_baseline.shape[1]
    num_samples = len(X_baseline)

    print(f"Baseline samples shape: {X_baseline.shape}")
    print(f"Number of features: {num_features}")
    print(f"Analyzing samples at indices: {baseline_indices}")

    # 2. Calculate baseline performance on the selected subset
    baseline_preds = model.predict(X_baseline)
    baseline_r2 = r2_score(y_baseline, baseline_preds)
    baseline_mse = mean_squared_error(y_baseline, baseline_preds)
    print(f"\nBaseline Performance (on selected {num_samples} samples):")
    print(f"  R² Score: {baseline_r2:.4f}")
    print(f"  MSE:      {baseline_mse:.4f}")

    # 3. Initialize results storage
    ablation_results = []
    importance_scores_r2 = {}
    importance_scores_mse = {}

    for j, feat_name in enumerate(feature_names):
        print(f"\n--- Ablating Feature: {feat_name} (Index {j}) ---")

        # Create a copy of the baseline data
        X_ablated = X_baseline.copy()

        # Set the specific feature column to its mean value from the TRAINING SET
        # Using training set statistics is often preferred to avoid data leakage
        feat_mean = np.mean(X_train_vals[:, j])
        X_ablated[:, j] = feat_mean

        # Alternatively, you can set it to zero: X_ablated[:, j] = 0

        # Predict with the ablated data
        ablated_preds = model.predict(X_ablated)

        # Calculate performance metrics after ablation
        ablated_r2 = r2_score(y_baseline, ablated_preds)
        ablated_mse = mean_squared_error(y_baseline, ablated_preds)

        # Calculate the drop in performance
        r2_drop = baseline_r2 - ablated_r2
        mse_increase = ablated_mse - baseline_mse

        importance_scores_r2[feat_name] = r2_drop
        importance_scores_mse[feat_name] = mse_increase

        ablation_results.append({
            'Feature_Name': feat_name,
            'Baseline_R2': baseline_r2,
            'Ablated_R2': ablated_r2,
            'R2_Drop': r2_drop,
            'Baseline_MSE': baseline_mse,
            'Ablated_MSE': ablated_mse,
            'MSE_Increase': mse_increase,
        })

        print(f"  Baseline R²: {baseline_r2:.4f} -> Ablated R²: {ablated_r2:.4f} -> R² Drop: {r2_drop:.4f}")
        print(
            f"  Baseline MSE: {baseline_mse:.4f} -> Ablated MSE: {ablated_mse:.4f} -> MSE Increase: {mse_increase:.4f}")

    # 4. Aggregate and Save Results
    ablation_df = pd.DataFrame(ablation_results)
    # Sort by R² drop (or MSE increase) to see most important features first
    ablation_df_sorted = ablation_df.sort_values(by='R2_Drop', ascending=False)
    ablation_df_sorted.to_excel('ablation_study_results.xlsx', index=False)
    print(f"\n消融实验结果已保存至 'ablation_study_results.xlsx'")

    # 5. Visualization using R² drop as the importance metric
    plt.figure(figsize=(12, 8))
    # Use the sorted dataframe for plotting
    sns.barplot(data=ablation_df_sorted.head(15), x='R2_Drop', y='Feature_Name')  # Show top 15
    plt.title('Ablation Study: R² Score Drop After Removing Each Feature\n(Top 15 Features)', fontsize=14)
    plt.xlabel('R² Score Drop (Higher = More Important)', fontsize=12)
    plt.ylabel('Feature Name', fontsize=12)
    plt.tight_layout()
    plt.savefig('ablation_feature_importance_by_r2_drop.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Alternative visualization using MSE increase
    plt.figure(figsize=(12, 8))
    sns.barplot(data=ablation_df_sorted.head(15), x='MSE_Increase', y='Feature_Name')  # Show top 15
    plt.title('Ablation Study: MSE Increase After Removing Each Feature\n(Top 15 Features)', fontsize=14)
    plt.xlabel('MSE Increase (Higher = More Important)', fontsize=12)
    plt.ylabel('Feature Name', fontsize=12)
    plt.tight_layout()
    plt.savefig('ablation_feature_importance_by_mse_increase.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n消融实验完成！")


# --- 在 ablation.py 的主程序中加载数据并执行分析 ---
if __name__ == "__main__":
    print("正在从 'oat_model_and_data.pkl' 加载模型和数据...")
    try:
        # 使用 pickle 加载数据
        with open('oat_model_and_data.pkl', 'rb') as f:
            loaded_data = pickle.load(f)

        print("模型和数据加载成功！")

        # 从加载的字典中提取数据
        model = loaded_data['model']
        X_train = loaded_data['X_train']
        X_test = loaded_data['X_test']

        # **重要：需要加载 y_test**
        y_test = loaded_data['y_test']  # 尝试获取 y_test
        if y_test is None:
            print("错误: 无法找到 'y_test'。消融实验需要真实标签来计算性能下降。")
            exit(1)  # 退出程序
        # 如果 y_test 是 Series，确保 X_test 也是对应的索引
        if hasattr(X_test, 'index') and hasattr(y_test, 'index'):
            y_test = y_test.loc[X_test.index]  # Align y_test with X_test's index if necessary

        feature_names = loaded_data.get('feature_names')
        if feature_names is None:
            print("错误: 无法找到 'feature_names'。")
            exit(1)

        # 消融实验
        # 选择一些测试样本进行分析 (例如，选择前几个样本)
        baseline_sample_indices = list(range(min(100, len(X_test))))  # Use first 100 samples or all if less

        # 执行消融实验
        perform_ablation_study(
            model=model,
            X_train=X_train,
            X_test=X_test,
            y_test=y_test,  # Pass y_test
            feature_names=feature_names,
            baseline_indices=baseline_sample_indices
        )

        print("\n消融实验流程已完成！")

    except FileNotFoundError:
        print("错误: 找不到 'oat_model_and_data.pkl' 文件。请确保该文件存在。")
    except KeyError as e:
        print(f"错误: 加载的数据中缺少键 '{e.args[0]}'。请检查 'oat_model_and_data.pkl' 的内容。")
    except Exception as e:
        print(f"加载模型和数据时发生错误: {e}")