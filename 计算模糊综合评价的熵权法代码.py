import numpy as np
# 顺序是：规模、效益、基建、应用
raw_data = np.array([
    [0.17, 0.56, 0.20, 0.19], 
    [0.85, 0.35, 0.39, 0.45], 
    [0.46, 0.48, 0.30, 0.38], 
    [0.14, 0.46, 0.07, 0.16], 
    [1.00, 0.21, 0.57, 0.42], 
    [0.08, 0.97, 0.86, 1.00], 
    [0.16, 1.00, 1.00, 0.98], 
    [0.49, 0.59, 0.62, 0.95]  
])

def get_entropy_weights(data):
    data = data + 0.0001
    
    # 计算比重矩阵 (每一行除以该列总和)
    prob_matrix = data / data.sum(axis=0)
    
    # 计算熵值
    n = len(data)
    ln_n = np.log(n)
    # 计算每一项 p*ln(p)
    ln_matrix = np.log(prob_matrix)
    temp = prob_matrix * ln_matrix
    # 求和得到熵值向量
    entropy = -np.sum(temp, axis=0) / ln_n
    
    # 计算权重
    weights = (1 - entropy) / np.sum(1 - entropy)
    return weights

# 3. 输出结果
weights = get_entropy_weights(raw_data)
print(f"计算出的权重为: {weights}")
print(f"权重总和校验: {np.sum(weights):.4f}")