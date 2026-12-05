import numpy as np
import itertools
import os
from tqdm import tqdm # 1. 导入 tqdm

def create_dummy_data(filename, num_inliers=50, num_outliers=50, dim=3):
    # ... (此函数不变) ...
    # 为了演示，我们让节点数多一点，更能体现进度条的作用
    print(f"--- Python: 生成模拟数据 ---")
    print(f"生成包含 {num_inliers} 内点和 {num_outliers} 外点的模拟数据...")

    # 定义一个模拟的3D刚体变换
    angle = np.pi / 4
    rotation_matrix = np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle), np.cos(angle), 0],
        [0, 0, 1]
    ])
    translation_vector = np.array([5, -3, 2])

    # 生成源点云内点
    src_inliers = np.random.rand(num_inliers, dim) * 10

    # 通过变换计算目标点云内点，并加入少量噪声
    tgt_inliers = src_inliers @ rotation_matrix.T + translation_vector
    tgt_inliers += np.random.randn(num_inliers, dim) * 0.05

    # 生成随机的离群点/外点
    src_outliers = np.random.rand(num_outliers, dim) * 20 - 5
    tgt_outliers = np.random.rand(num_outliers, dim) * 20 - 5

    # 合并数据
    src_points = np.vstack([src_inliers, src_outliers])
    tgt_points = np.vstack([tgt_inliers, tgt_outliers])

    matches = np.hstack([src_points, tgt_points])
    np.random.shuffle(matches)

    np.savetxt(filename, matches, fmt='%.8f')
    print(f"模拟数据已保存到 {filename}")
    return matches

def are_matches_compatible(match1, match2, threshold):
    """
    检查两个匹配是否几何一致。
    """
    src_p1 = match1[:3]
    tgt_p1 = match1[3:]

    src_p2 = match2[:3]
    tgt_p2 = match2[3:]

    dist_src = np.linalg.norm(src_p1 - src_p2)
    dist_tgt = np.linalg.norm(tgt_p1 - tgt_p2)

    return abs(dist_src - dist_tgt) < threshold


def build_graph_and_save(matches, output_file, dist_threshold):
    """
    根据匹配点和距离阈值构建图，并保存为edgelist格式。
    (已集成 tqdm 进度条)
    """
    num_matches = len(matches)
    print(f"\n--- Python: 构建图 ---")
    print(f"从 {num_matches} 个匹配点 (节点) 开始...")

    edges = []

    # 2. 计算组合的总数，用于tqdm显示总进度
    # n个元素中取2个的组合数公式为: n * (n-1) / 2
    total_combinations = num_matches * (num_matches - 1) // 2

    # 3. 将 itertools.combinations 用 tqdm() 包裹起来
    #    - desc: 进度条的描述文字
    #    - total: 循环的总次数
    combination_iterator = itertools.combinations(range(num_matches), 2)
    progress_bar = tqdm(combination_iterator, desc="正在构建图的边", total=total_combinations)

    # 遍历所有唯一的匹配点对
    for i, j in progress_bar:
        if are_matches_compatible(matches[i], matches[j], dist_threshold):
            edges.append((i, j))

    num_edges = len(edges)
    print(f"\n图构建完成，包含 {num_matches} 个节点和 {num_edges} 条边。")

    # 保存为edgelist文件
    with open(output_file, 'w') as f:
        f.write(f"{num_matches} {num_edges}\n")
        for u, v in edges:
            f.write(f"{u} {v}\n")
    print(f"图已保存为 edgelist 格式到 {output_file}")


if __name__ == "__main__":
    # --- 参数设置 ---
    data_file = "../test_data/corr.txt"
    output_edgelist_file = "../test_data/graph_corr.edgelist"
    DISTANCE_THRESHOLD = 0.05

    # 为了更好地演示进度条，我们使用多一点的数据
    if not os.path.exists(data_file):
        match_data = create_dummy_data(data_file, num_inliers=400, num_outliers=100)
    else:
        print(f"--- Python: 加载数据 ---")
        match_data = np.loadtxt(data_file)

    build_graph_and_save(match_data, output_edgelist_file, DISTANCE_THRESHOLD)
    print("\nPython 预处理完成。")