import numpy as np

def fuzzy_evaluation_auto_fixed():
    print("=== 模糊综合评价自动计算工具 (修正版) ===")
    
    # 1. 设置参数
    m = 5 
    scores = np.array([100, 80, 60, 40, 20])
    
    # 2. 输入数据
    raw_data = np.array([
        [1.00, 0.21, 0.57, 0.42], # 黑龙江
        [0.85, 0.35, 0.39, 0.45], # 河南
        [0.49, 0.59, 0.62, 0.95], # 江苏
        [0.16, 1.00, 1.00, 0.98], # 广东
        [0.08, 0.97, 0.86, 1.00], # 浙江
        [0.46, 0.48, 0.30, 0.38], # 四川
        [0.17, 0.56, 0.20, 0.19], # 陕西
        [0.14, 0.46, 0.07, 0.16]  # 贵州
    ])
    
    # 3. 输入权重向量 A
    A = np.array([0.3856, 0.1305, 0.2535, 0.2304]) 
    print(f"权重向量 A: {A}")

    num_provinces = raw_data.shape[0]
    
    print(f"\n正在计算 {num_provinces} 个省份的评价结果...")
    # 强: > 0.9
    # 较强: 0.7 - 0.9
    # 中: 0.5 - 0.7
    # 较弱: 0.3 - 0.5
    # 弱: < 0.3
    # 这样 0.57 
    
    for i in range(num_provinces):
        R = np.zeros((4, m)) 
        
        for j in range(4):
            val = raw_data[i, j]
            
            # 等级1 (强): >0.9 为1, 0.7-0.9 上升
            if val >= 0.9: R[j, 0] = 1
            elif val >= 0.7: R[j, 0] = (val - 0.7) / 0.2
            
            # 等级2 (较强): 0.7-0.9 下降, 0.5-0.7 上升
            if val >= 0.7 and val <= 0.9: R[j, 1] = 1 - R[j, 0]
            elif val >= 0.5: R[j, 1] = (val - 0.5) / 0.2
            
            # 等级3 (中): 0.5-0.7 下降, 0.3-0.5 上升
            if val >= 0.5 and val <= 0.7: R[j, 2] = 1 - R[j, 1]
            elif val >= 0.3: R[j, 2] = (val - 0.3) / 0.2
            
            # 等级4 (较弱): 0.3-0.5 下降, 0.1-0.3 上升
            if val >= 0.3 and val <= 0.5: R[j, 3] = 1 - R[j, 2]
            elif val >= 0.1: R[j, 3] = (val - 0.1) / 0.2
            
            # 等级5 (弱): <0.1
            if val <= 0.1: R[j, 4] = 1
            elif val < 0.3: R[j, 4] = 1 - R[j, 3]
            
            # 归一化
            if R[j].sum() > 0:
                R[j] = R[j] / R[j].sum()

        # 5. 模糊合成
        B = np.dot(A, R)
        final_score = np.dot(B, scores.T)
        
        # 6. 输出
        province_names = ["黑龙江", "河南", "江苏", "广东", "浙江", "四川", "陕西", "贵州"]
        rank_names = ["强", "较强", "中", "较弱", "弱"]
        best_rank = rank_names[np.argmax(B)]
        
        print(f"\n--- {province_names[i]} ---")
        B_formatted = [f"{x:.3f}" for x in B]
        print(f"隶属度向量 B: {B_formatted}")
        print(f"最大隶属度等级: {best_rank}")
        print(f"综合计算得分: {final_score:.2f}")
fuzzy_evaluation_auto_fixed()