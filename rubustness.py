import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import ast  # 用于解析params列中的字典字符串

# 1. 读取网格搜索结果
df = pd.read_excel('grid_search_results.xlsx')

# 2. 解析params列（假设params列是字符串形式的字典）
try:
    # 尝试将params列转换为字典
    df['params'] = df['params'].apply(ast.literal_eval)

    # 提取关键超参数（根据您的实际参数名调整）
    df['num_leaves'] = df['params'].apply(lambda x: x.get('num_leaves', np.nan))
    df['min_gain_to_split'] = df['params'].apply(lambda x: x.get('min_gain_to_split', np.nan))
    df['learning_rate'] = df['params'].apply(lambda x: x.get('learning_rate', np.nan))

    # 保留需要的列
    df = df[['num_leaves', 'min_gain_to_split', 'learning_rate', 'val_r2', 'val_rmse', 'params']]

    # 检查数据
    print("数据预处理后前5行:")
    print(df.head())

except Exception as e:
    print("参数解析失败，请检查params列格式:", e)
    # 如果params列已经是字典，可跳过此步骤
    df = df[['num_leaves', 'min_gain_to_split', 'learning_rate', 'val_r2', 'val_rmse', 'params']]

# 3. 创建3D散点图
fig = plt.figure(figsize=(14, 11))
ax = fig.add_subplot(111, projection='3d')

# 绘制所有点，颜色表示验证集R²分数
scatter = ax.scatter(df['num_leaves'], df['min_gain_to_split'], df['learning_rate'],
                     c=df['val_r2'], cmap='viridis', s=60, alpha=0.7)

# 添加标签和标题
ax.set_xlabel('num_leaves', fontsize=12, labelpad=10)
ax.set_ylabel('min_gain_to_split', fontsize=12, labelpad=10)
ax.set_zlabel('learning_rate', fontsize=12, labelpad=10)
ax.set_title('All Hyperparameter Combinations\n(Color = Validation R² Score)', fontsize=14, pad=20)

# 添加颜色条
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Validation R²', rotation=270, labelpad=15)

# 设置坐标轴范围（根据实际数据调整）
ax.set_xlim(df['num_leaves'].min() - 1, df['num_leaves'].max() + 1)
ax.set_ylim(df['min_gain_to_split'].min() - 0.05, df['min_gain_to_split'].max() + 0.05)
ax.set_zlim(df['learning_rate'].min() - 0.005, df['learning_rate'].max() + 0.005)

# 优化布局
plt.tight_layout()

# 保存高清图
plt.savefig('all_hyperparameters_3d.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"已绘制 {len(df)} 个参数组合的3D散点图")
print(f"R²分数范围: {df['val_r2'].min():.3f} ～ {df['val_r2'].max():.3f}")