import json
import networkx as nx
from pyvis.network import Network
import os
import time

# --- 可调参数 ---
GRAPH_SIZE_THRESHOLD_FOR_SUBSETTING = 500

def create_final_visualization(graph, top_cliques, output_filename="interactive_cliques_final.html"):
    print("--- Python: 开始创建【最终功能版】交互式可视化 ---")

    # 1. 智能决定要可视化的图
    if graph.number_of_nodes() > GRAPH_SIZE_THRESHOLD_FOR_SUBSETTING:
        print(f"图节点数 ({graph.number_of_nodes()}) > {GRAPH_SIZE_THRESHOLD_FOR_SUBSETTING}，切换到子图优化模式。")
        core_nodes = set()
        for clique_info in top_cliques:
            core_nodes.update(clique_info['nodes'])
        nodes_to_include = set(core_nodes)
        for node in core_nodes:
            nodes_to_include.update(graph.neighbors(node))
        graph_to_visualize = graph.subgraph(list(nodes_to_include))
        print(f"将可视化 {graph_to_visualize.number_of_nodes()} 个节点。")
    else:
        print(f"图节点数 ({graph.number_of_nodes()}) <= {GRAPH_SIZE_THRESHOLD_FOR_SUBSETTING}，将显示完整的图。")
        graph_to_visualize = graph

    # 2. 创建 Pyvis 网络对象
    net = Network(height="90vh", width="100%", directed=False, cdn_resources='in_line')
    net.from_nx(graph_to_visualize)

    # 3. 为节点添加团归属信息（作为 group 属性）
    # 创建一个节点 -> 团ID列表的映射
    node_to_cliques = {}
    clique_colors = ['#FF0000', '#0000FF', '#00FF00', '#FFA500', '#800080',
                     '#FFC0CB', '#00FFFF', '#A52A2A', '#808000', '#4B0082']

    for i, clique_info in enumerate(top_cliques):
        clique_id = i + 1
        for node in clique_info['nodes']:
            if node not in node_to_cliques:
                node_to_cliques[node] = []
            node_to_cliques[node].append(clique_id)

    # 为 pyvis 节点设置初始颜色和 group 数据
    for node in net.nodes:
        node_id = int(node['id'])
        if node_id in node_to_cliques:
            memberships = sorted(node_to_cliques[node_id])
            primary_clique_id = memberships[0]
            node['color'] = clique_colors[(primary_clique_id - 1) % len(clique_colors)]
            node['size'] = 25
            clique_list_str = ', '.join(f"#{c_id}" for c_id in memberships)
            node['title'] = f"Node {node_id}\n(Member of Cliques: {clique_list_str})"
            # 存储所有团归属，供 JS 使用
            node['groups'] = memberships
        else:
            node['color'] = 'lightgray'
            node['size'] = 15
            node['title'] = f"Node {node_id}"

    # 4. 【关键修复】提供完整的、有效的 JSON 配置字符串
    physics_options = """
    const options = {
      "physics": {
        "enabled": true,
        "forceAtlas2Based": {
          "theta": 0.5,
          "gravitationalConstant": -50,
          "centralGravity": 0.01,
          "springConstant": 0.08,
          "springLength": 100,
          "damping": 0.4,
          "avoidOverlap": 0.2
        },
        "solver": "forceAtlas2Based",
        "stabilization": {
          "enabled": true,
          "iterations": 1000,
          "updateInterval": 50
        }
      },
      "interaction": {
        "dragNodes": true,
        "dragView": true,
        "zoomView": true,
        "hover": true
      }
    }
    """
    net.set_options(physics_options)

    # 5. 生成 HTML 并注入自定义的交互逻辑
    html_content = net.generate_html()

    # 准备团数据，以便注入到 HTML 中
    clique_data_for_js = {f"Clique #{i+1}": c['nodes'] for i, c in enumerate(top_cliques)}
    clique_data_json = json.dumps(clique_data_for_js)

    # 创建下拉菜单和控制它的 JavaScript 代码
    custom_html_injection = f"""
    <style>
        .clique-selector {{
            position: absolute;
            top: 10px;
            left: 10px;
            z-index: 100;
            background-color: white;
            padding: 5px;
            border: 1px solid #ccc;
            border-radius: 5px;
            font-family: sans-serif;
        }}
    </style>
    
    <div class="clique-selector">
        <label for="cliqueSelect">Highlight Clique:</label>
        <select id="cliqueSelect">
            <option value="none">-- Show All --</option>
        </select>
    </div>

    <script type="text/javascript">
        // 等待网络图完全加载
        network.on("stabilizationIterationsDone", function () {{
            network.setOptions({{ physics: false }});
        }});

        // 将 Python 传递过来的团数据挂载到 window 对象
        window.cliqueData = {clique_data_json};
        
        const select = document.getElementById('cliqueSelect');
        // 动态填充下拉菜单选项
        Object.keys(window.cliqueData).forEach(cliqueName => {{
            const option = document.createElement('option');
            option.value = cliqueName;
            option.textContent = cliqueName;
            select.appendChild(option);
        }});

        // 添加事件监听器
        select.addEventListener('change', function() {{
            const selectedClique = this.value;
            const allNodes = network.body.data.nodes;
            const nodesToUpdate = [];

            if (selectedClique === 'none') {{
                // 恢复所有节点的正常外观
                allNodes.getIds().forEach(nodeId => {{
                    const originalNode = allNodes.get(nodeId);
                    nodesToUpdate.push({{ id: nodeId, color: originalNode.startColor, opacity: 1 }});
                }});
            }} else {{
                const cliqueNodes = new Set(window.cliqueData[selectedClique]);
                allNodes.getIds().forEach(nodeId => {{
                    // 保存节点的初始颜色，如果尚未保存
                    if (!allNodes.get(nodeId).startColor) {{
                         allNodes.update({{id: nodeId, startColor: allNodes.get(nodeId).color.background}});
                    }}
                    
                    if (cliqueNodes.has(nodeId)) {{
                        // 高亮属于所选团的节点
                        nodesToUpdate.push({{ id: nodeId, opacity: 1 }});
                    }} else {{
                        // 淡化不属于所选团的节点
                        nodesToUpdate.push({{ id: nodeId, opacity: 0.2 }});
                    }}
                }});
            }}
            allNodes.update(nodesToUpdate);
        }});
    </script>
    """

    # 将自定义部分注入到 <body> 标签的末尾
    final_html = html_content.replace("</body>", custom_html_injection + "</body>")

    # 6. 保存最终的 HTML 文件
    try:
        with open(output_filename, "w", encoding="utf-8") as f:
            f.write(final_html)
        print(f"\\n--- 【最终功能版】交互式可视化文件已生成 ---")
        print(f"请在您的浏览器中打开: {os.path.abspath(output_filename)}")
    except Exception as e:
        print(f"写入文件时发生严重错误: {e}")

if __name__ == "__main__":
    time.sleep(0.05)
    # graph_file = "../test_data/graph.edgelist"
    # cliques_file = "../test_data/cliques_result.json"
    graph_file = "../test_data/graph_corr.edgelist"
    cliques_file = "../test_data/cliques_result_corr.json"
    if not os.path.exists(graph_file) or not os.path.exists(cliques_file):
        print(f"错误: 无法在指定路径找到文件。请确保以下文件存在:")
        print(f"  - {os.path.abspath(graph_file)}")
        print(f"  - {os.path.abspath(cliques_file)}")
        exit()
    G = nx.read_edgelist(graph_file, nodetype=int)
    with open(cliques_file, 'r', encoding='utf-8') as f:
        cliques_data = json.load(f)
    if not cliques_data:
        print("结果文件中没有找到团，无法进行可视化。")
        exit()
    create_final_visualization(G, cliques_data)