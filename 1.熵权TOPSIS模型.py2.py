import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
file_path = r'C:\Users\59709\Desktop\新建 XLSX 工作表 (2).xlsx'
data = pd.read_excel(file_path, index_col=0)

# 数据标准化为极大型指标
def standardize_data(df, min_columns):
    result_df = df.copy() 
    for column in df.columns:
        max_val = df[column].max()
        min_val = df[column].min()
        
        # 防止分母为0
        if max_val == min_val:
            result_df[column] = 0 
            continue
            
        if column in min_columns:  # 极小型指标
            result_df[column] = (max_val - df[column]) / (max_val - min_val)
        else:  # 极大型指标
            result_df[column] = (df[column] - min_val) / (max_val - min_val)
    return result_df

# 计算熵权
def calculate_entropy_weights(df):
    prob_matrix = df.div(df.sum(axis=0), axis=1)
    prob_matrix = prob_matrix.replace(0, np.finfo(float).eps) 
    
    entropy = -np.sum(prob_matrix * np.log(prob_matrix), axis=0) / np.log(len(df))
    weights = (1 - entropy) / (1 - entropy).sum()
    return weights

# 执行TOPSIS算法
def topsis(df, weights):
    # 向量归一化
    norm_factor = np.sqrt((df ** 2).sum(axis=0))
    norm_factor[norm_factor == 0] = 1
    normalized_df = df.div(norm_factor, axis=1)
    
    weighted_normalized_df = normalized_df.mul(weights, axis=1)
    
    ideal_best = weighted_normalized_df.max()
    ideal_worst = weighted_normalized_df.min()
    
    distance_to_best = np.sqrt(((weighted_normalized_df - ideal_best) ** 2).sum(axis=1))
    distance_to_worst = np.sqrt(((weighted_normalized_df - ideal_worst) ** 2).sum(axis=1))
    
    relative_closeness = distance_to_worst / (distance_to_best + distance_to_worst)
    return relative_closeness
try:
    min_columns_input = input("请输入极小型指标的列索引（从1开始计数，用空格分隔）: ").split()
    min_columns_index = [int(i) for i in min_columns_input]
    
    # 根据索引获取列名
    min_columns = [data.columns[i-1] for i in min_columns_index]
    print(f"识别到的极小型指标列为: {min_columns}")
except ValueError:
    print("输入格式错误，请输入数字。")
    exit()

# 步骤1：标准化
standardized_data = standardize_data(data, min_columns)

# 步骤2：计算权重
weights = calculate_entropy_weights(standardized_data)
weights_series = pd.Series(weights, index=standardized_data.columns)

# 步骤3：TOPSIS计算
topsis_scores = topsis(standardized_data, weights_series)

# 步骤4：结果整合
data['TOPSIS_Score'] = topsis_scores.values
data['Rank'] = data['TOPSIS_Score'].rank(ascending=False).astype(int)

# 保存结果
output_path = 'processed_data_with_topsis.xlsx'
data.to_excel(output_path, index=True) 
plt.figure(figsize=(12, 8))
plt.bar(data.index, data['TOPSIS_Score'], color='skyblue')

plt.xlabel('Province', fontsize=12)       # X轴标签
plt.ylabel('TOPSIS Score', fontsize=12)   # Y轴标签
plt.title('TOPSIS Evaluation Results by Province', fontsize=14) # 标题

# 设置网格
plt.grid(True, axis='y', linestyle='--', alpha=0.7)
plt.xticks(rotation=0) 

plt.tight_layout()
plt.savefig('topsis_scores.png', format='png', dpi=300)
plt.show()

print("-" * 30)
print(" 处理完成！")
print(" 结果已保存至:", output_path)
print(" 图表已保存至: topsis_scores.png")
print("-" * 30)
print("各指标权重如下：")
for col, weight in weights_series.items():
    print(f'   {col}: {weight:.4f}')
print("-" * 30)
print("最终排名：")
print(data.sort_values('TOPSIS_Score', ascending=False)[['TOPSIS_Score', 'Rank']])