import json

import networkx as nx
import matplotlib.pyplot as plt
import os

def visualize_clique_in_context(graph, clique_nodes, output_filename):
    """
    可视化方案一：在团的“邻里环境”中高亮显示团。
    这会显示团本身，以及与团中节点直接相连的邻居节点。
    """
    clique_node_set = set(clique_nodes)

    # 找到团的所有邻居节点（不包括团自身节点）
    neighbors = set()
    for node in clique_node_set:
        neighbors.update(n for n in graph.neighbors(node) if n not in clique_node_set)

    # 创建一个只包含团和其邻居的子图
    nodes_to_draw = list(clique_node_set.union(neighbors))
    subgraph = graph.subgraph(nodes_to_draw)

    plt.figure(figsize=(12, 12))
    pos = nx.spring_layout(subgraph, k=0.5, iterations=50)

    # 绘制节点
    node_colors = ['red' if node in clique_node_set else 'lightblue' for node in subgraph.nodes()]
    node_sizes = [600 if node in clique_node_set else 300 for node in subgraph.nodes()]
    nx.draw_networkx_nodes(subgraph, pos, node_color=node_colors, node_size=node_sizes)

    # 绘制边
    edge_colors = ['red' if u in clique_node_set and v in clique_node_set else 'gray' for u, v in subgraph.edges()]
    edge_widths = [2.0 if u in clique_node_set and v in clique_node_set else 0.5 for u, v in subgraph.edges()]
    nx.draw_networkx_edges(subgraph, pos, edge_color=edge_colors, width=edge_widths, alpha=0.8)

    # 绘制标签
    nx.draw_networkx_labels(subgraph, pos, font_size=10, font_color='black')

    plt.title(f"Clique (Size {len(clique_nodes)}) and its Neighborhood", size=16)
    plt.axis('off')
    plt.savefig(output_filename, bbox_inches='tight')
    plt.close()
    print(f"可视化图像已保存到: {output_filename}")

def visualize_clique_heatmap(graph, clique_nodes, output_filename):
    """
    可视化方案二：使用邻接矩阵热力图显示团的紧密性。
    """
    # 重新排列节点顺序，将团的节点放在前面
    ordered_nodes = clique_nodes + [n for n in graph.nodes() if n not in clique_nodes]

    # 根据新顺序创建邻接矩阵
    adj_matrix = nx.to_numpy_array(graph, nodelist=ordered_nodes)

    plt.figure(figsize=(10, 10))
    plt.imshow(adj_matrix, cmap='viridis', interpolation='none')

    # 在团的位置画一个红色方框以突出显示
    rect = plt.Rectangle((-0.5, -0.5), len(clique_nodes), len(clique_nodes),
                         linewidth=2, edgecolor='red', facecolor='none')
    plt.gca().add_patch(rect)

    plt.title(f"Adjacency Matrix (Clique of size {len(clique_nodes)} highlighted)", size=14)
    plt.xlabel("Nodes (Clique nodes are first)")
    plt.ylabel("Nodes (Clique nodes are first)")
    plt.savefig(output_filename, bbox_inches='tight')
    plt.close()
    print(f"热力图已保存到: {output_filename}")


if __name__ == "__main__":
    # --- 文件路径设置 ---
    graph_file = "../test_data/graph.edgelist"
    cliques_file = "../test_data/cliques_result.json"

    if not os.path.exists(graph_file) or not os.path.exists(cliques_file):
        print(f"错误: 确保 '{graph_file}' 和 '{cliques_file}' 文件存在于当前目录。")
        print("请先运行 Python 预处理脚本和 C++ 团搜索程序。")
        exit()

    # 1. 加载图
    print(f"--- Python: 加载图 '{graph_file}' ---")
    G = nx.read_edgelist(graph_file, nodetype=int)

    # 2. 加载团结果
    print(f"--- Python: 加载团结果 '{cliques_file}' ---")
    with open(cliques_file, 'r') as f:
        top_cliques = json.load(f)

    if not top_cliques:
        print("结果文件中没有找到团，无法进行可视化。")
        exit()

    # 3. 为最大的团生成可视化
    largest_clique = top_cliques[0] # 可视化Top-1的团
    clique_size = largest_clique['size']
    clique_nodes = largest_clique['nodes']

    print(f"\n--- Python: 开始为最大的团 (大小为 {clique_size}) 生成可视化图像 ---")

    # 使用第一种方法可视化
    output_image_context = f"clique_visualization_context_size_{clique_size}.png"
    visualize_clique_in_context(G, clique_nodes, output_image_context)

    # 使用第二种方法可视化
    # 注意：如果图非常大（>2000节点），生成热力图可能会很慢且消耗大量内存
    if G.number_of_nodes() < 2000:
        output_image_heatmap = f"clique_visualization_heatmap_size_{clique_size}.png"
        visualize_clique_heatmap(G, clique_nodes, output_image_heatmap)
    else:
        print(f"图的节点数 ({G.number_of_nodes()}) 过大，跳过热力图可视化。")