//
// Created by Jeffery_Xeom on 2025/10/12.
// Project: MAC_SHARP
// File: find_cliques.cpp
//
// Project: MAC_SHARP
// File: find_cliques.cpp
//
// Windows/MSVC-compliant version with performance timers and stats.

#include <iostream>
#include <vector>
#include <fstream>
#include <algorithm>
#include <set>
#include <string>
#include <chrono> // 1. 引入 chrono 库用于计时

#define NOMINMAX
#include <windows.h>

extern "C" {
#include <igraph/igraph.h>
}

using Clique = std::vector<int>;

bool compareCliques(const Clique& a, const Clique& b) {
    return a.size() > b.size();
}

int main(int argc, char* argv[]) {
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);

    auto program_start_time = std::chrono::high_resolution_clock::now();

    if (argc != 4) {
        std::cerr << "用法: " << argv[0] << " <graph_file.edgelist> <K> <output_cliques.json>" << std::endl;
        return 1;
    }
    const char* graph_filename = argv[1];
    const int K = std::stoi(argv[2]);
    const char* output_filename = argv[3];

    std::cout << "--- C++: 开始团搜索 (带性能分析) ---" << std::endl;
    std::cout << "输入文件: " << graph_filename << ", 寻找 Top " << K << " 个团" << std::endl;
    std::cout << "结果将保存到: " << output_filename << std::endl << std::endl;

    // --- [阶段一: 图加载] ---
    auto stage_start_time = std::chrono::high_resolution_clock::now();

    FILE* graph_file = nullptr;
    if (errno_t err = fopen_s(&graph_file, graph_filename, "r"); err != 0 || graph_file == nullptr) {
        std::cerr << "错误: 无法打开图文件 " << graph_filename << std::endl;
        return 1;
    }

    igraph_t g;
    igraph_read_graph_edgelist(&g, graph_file, 0, false);
    fclose(graph_file);

    auto stage_end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stage_end_time - stage_start_time);
    std::cout << "[TIMER] 阶段一: 图加载完成。耗时: " << duration.count() << " ms" << std::endl;
    std::cout << "[INFO]  原图节点数: " << igraph_vcount(&g) << ", 边数: " << igraph_ecount(&g) << std::endl << std::endl;

    // --- [阶段二: K-核分解] ---
    stage_start_time = std::chrono::high_resolution_clock::now();

    igraph_vector_int_t coreness;
    igraph_vector_int_init(&coreness, 0);
    igraph_coreness(&g, &coreness, IGRAPH_ALL);

    stage_end_time = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(stage_end_time - stage_start_time);
    std::cout << "[TIMER] 阶段二: K-核分解完成。耗时: " << duration.count() << " ms" << std::endl;

    int k_max = 0;
    if (igraph_vcount(&g) > 0) {
        k_max = static_cast<int>(igraph_vector_int_max(&coreness));
    }
    std::cout << "[INFO]  图的最大核数(退化度)为: " << k_max << std::endl;

    // --- [新增: 显示 k_max-核 过滤后的图信息] ---
    { // 使用花括号创建局部作用域，自动管理内存
        igraph_vector_int_t vertices_in_main_core;
        igraph_vector_int_init(&vertices_in_main_core, 0);
        for (long i = 0; i < igraph_vector_int_size(&coreness); ++i) {
            if (VECTOR(coreness)[i] >= k_max) {
                igraph_vector_int_push_back(&vertices_in_main_core, i);
            }
        }
        igraph_t main_core_subgraph;
        igraph_induced_subgraph(&g, &main_core_subgraph, igraph_vss_vector(&vertices_in_main_core), IGRAPH_SUBGRAPH_AUTO);

        std::cout << "[INFO]  k_max-核(搜索主区域)过滤后剩余 " << igraph_vcount(&main_core_subgraph) << " 个节点, "
                  << igraph_ecount(&main_core_subgraph) << " 条边。" << std::endl << std::endl;

        igraph_vector_int_destroy(&vertices_in_main_core);
        igraph_destroy(&main_core_subgraph);
    }

    // --- [阶段三: 团搜索] ---
    stage_start_time = std::chrono::high_resolution_clock::now();

    std::set<Clique> unique_cliques;
    std::cout << "--- 开始降核迭代搜索 ---" << std::endl;
    for (int k_level = k_max; k_level >= 1; --k_level) {
        // ... (循环内部逻辑不变) ...
        igraph_vector_int_t vertices_in_core;
        igraph_vector_int_init(&vertices_in_core, 0);
        for (long i = 0; i < igraph_vector_int_size(&coreness); ++i) {
            if (VECTOR(coreness)[i] >= k_level) {
                igraph_vector_int_push_back(&vertices_in_core, i);
            }
        }
        if (igraph_vector_int_empty(&vertices_in_core)) {
            igraph_vector_int_destroy(&vertices_in_core);
            continue;
        }
        igraph_t subgraph;
        igraph_induced_subgraph(&g, &subgraph, igraph_vss_vector(&vertices_in_core), IGRAPH_SUBGRAPH_AUTO);
        igraph_vector_int_list_t cliques_in_subgraph;
        igraph_vector_int_list_init(&cliques_in_subgraph, 0);
        igraph_maximal_cliques(&subgraph, &cliques_in_subgraph, 0, 0);

        for (long i = 0; i < igraph_vector_int_list_size(&cliques_in_subgraph); ++i) {
            igraph_vector_int_t* clique_ptr = igraph_vector_int_list_get_ptr(&cliques_in_subgraph, i);
            Clique current_clique;
            current_clique.reserve(igraph_vector_int_size(clique_ptr));
            for (long j = 0; j < igraph_vector_int_size(clique_ptr); ++j) {
                current_clique.push_back(VECTOR(vertices_in_core)[(int)VECTOR(*clique_ptr)[j]]);
            }
            std::sort(current_clique.begin(), current_clique.end());
            unique_cliques.insert(current_clique);
        }

        igraph_vector_int_list_destroy(&cliques_in_subgraph);
        igraph_destroy(&subgraph);
        igraph_vector_int_destroy(&vertices_in_core);

        if (unique_cliques.size() >= static_cast<size_t>(K)) {
            std::cout << "在 " << k_level << "-核中已找到足够数量的团，提前终止搜索。" << std::endl;
            break;
        }
    }
    std::cout << "--- 降核迭代搜索结束 ---" << std::endl;

    stage_end_time = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(stage_end_time - stage_start_time);
    std::cout << "[TIMER] 阶段三: 团搜索完成。耗时: " << duration.count() << " ms" << std::endl;
    std::cout << "[INFO]  共找到 " << unique_cliques.size() << " 个独立的极大团。" << std::endl << std::endl;

    // --- [阶段四: 结果处理与保存] ---
    stage_start_time = std::chrono::high_resolution_clock::now();

    std::vector<Clique> final_cliques(unique_cliques.begin(), unique_cliques.end());
    std::sort(final_cliques.begin(), final_cliques.end(), compareCliques);

    int num_to_print = std::min(static_cast<int>(final_cliques.size()), K);
    if (num_to_print == 0) {
        std::cout << "未在图中找到任何团。" << std::endl;
    }

    std::ofstream outputFile(output_filename);
    if (!outputFile.is_open()) {
        std::cerr << "错误: 无法创建输出文件 " << output_filename << std::endl;
    } else {
        outputFile << "[" << std::endl;
        for (int i = 0; i < num_to_print; ++i) {
            const auto& clique = final_cliques[i];
            // 写入到JSON文件
            outputFile << "  {" << std::endl;
            outputFile << "    \"size\": " << clique.size() << "," << std::endl;
            outputFile << "    \"nodes\": [";
            for (size_t j = 0; j < clique.size(); ++j) {
                outputFile << clique[j] << (j == clique.size() - 1 ? "" : ", ");
            }
            outputFile << "]" << std::endl;
            outputFile << "  }" << (i == num_to_print - 1 ? "" : ",") << std::endl;
        }
        outputFile << "]" << std::endl;
        outputFile.close();
    }

    stage_end_time = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(stage_end_time - stage_start_time);
    std::cout << "[TIMER] 阶段四: 结果处理与保存完成。耗时: " << duration.count() << " ms" << std::endl;
    std::cout << "[INFO]  Top " << num_to_print << " 结果已打印到控制台并保存到 " << output_filename << std::endl << std::endl;

    // 打印 Top-K 结果到控制台
    std::cout << "--- Top " << K << " 极大团搜索结果 ---" << std::endl;
    for (int i = 0; i < num_to_print; ++i) {
        const auto& clique = final_cliques[i];
        std::cout << "团 #" << i + 1 << " (大小: " << clique.size() << "): ";
        for (int node : clique) {
            std::cout << node << " ";
        }
        std::cout << std::endl;
    }

    int last_clique_size = 1000;
    int current_clique_count = 0;
    for (const auto & final_clique : final_cliques) {
        if (last_clique_size > static_cast<int>(final_clique.size())) {
            std::cout << "[INFO]  团大小 " << final_clique.size() << " 的团有 " << current_clique_count + 1 << " 个。" << std::endl;
            last_clique_size = static_cast<int>(final_clique.size());
        } else {
            current_clique_count++;
        }
    }


    // --- 内存清理 ---
    igraph_vector_int_destroy(&coreness);
    igraph_destroy(&g);

    auto program_end_time = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(program_end_time - program_start_time);
    std::cout << "\n[TIMER] 程序总运行时间: " << duration.count() << " ms" << std::endl;

    return 0;
}