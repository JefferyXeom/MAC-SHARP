//
// Created by Jeffery_Xeom on 2025/9/7.
// Project: MAC_SHARP
// File: MacConfigDataset.hpp
//
// Dataset evaluation configuration types + YAML parsing helpers.
//
#pragma once

#include <yaml-cpp/yaml.h>
#include <string>

#include "CommonTypes.hpp"  // LOG_* macros

/**
 * @brief Per-dataset evaluation configuration loaded from YAML.
 *
 * The structure holds both absolute thresholds (meters/degrees) and optional
 * multiplier-based definitions (e.g., U3M uses multipliers w.r.t. mesh resolution).
 * To keep the rest of the pipeline simple, we expose helpers that return the
 * *effective* absolute thresholds:
 *   - getActualInlierThreshold()
 *   - getActualClusteringDistanceThreshold()
 *
 * Resolution priority when multipliers are used:
 *   1) meshResolution (explicitly provided in YAML for this dataset), if > 0
 *   2) runtimeMeshResolution (set by algorithm after loading point clouds), if > 0
 * If both are missing and only multipliers are provided, a warning is logged and a
 * conservative fallback is used (defaults kept from initialization).
 */
struct DatasetConfig {
    // Dataset identification, only for evaluation
    std::string datasetName;

    // --- Absolute thresholds (preferred when present) ---
    // Units:
    //   * rotationErrorThreshold: degrees
    //   * translationErrorThreshold: meters
    //   * inlierThreshold: meters
    //   * clusteringAngleThreshold: degrees
    //   * clusteringDistanceThreshold: meters
    //   * successRMSEThreshold: meters
    float reThresh = 15.0f;
    float teThresh = 0.30f;
    float inlierEvaThresh = 0.10f;
    float clusterAngThresh = 5.0f;
    float clusterDistThresh = 0.10f;
    float successRmseThresh = 0.20f; // 配准成功的RMSE阈值

    // --- Optional multiplier-based definitions (U3M style) ---
    // If > 0, the corresponding absolute value should be resolved using resolution.
    float inlierThreshMultiplier = 0.0f;
    float clusterDistThreshMultiplier = 0.0f;

    // --- Resolution hints (meters) ---
    // meshResolution: dataset-scope, provided in YAML; takes precedence when > 0
    // runtimeMeshResolution: provided by the algorithm after loading the clouds
    float meshResolution = 0.0f;
    float runtimeMeshResolution = 0.0f;

    /**
     * @brief Load dataset config from the YAML evaluation.datasets.<name> node.
     * @param node YAML node containing the dataset section.
     * @param name Dataset name key from YAML (e.g., "3DMatch", "U3M").
     */
    void load(const YAML::Node &node, const std::string &name) {
        datasetName = name;

        // Absolute paths: all are optional with sensible defaults.
        if (node["rotationErrorThreshold"]) reThresh = node["rotationErrorThreshold"].as<float>(reThresh);
        if (node["translationErrorThreshold"]) teThresh = node["translationErrorThreshold"].as<float>(teThresh);
        if (node["inlierThreshold"]) inlierEvaThresh = node["inlierThreshold"].as<float>(inlierEvaThresh);
        if (node["clusteringAngleThreshold"]) {
            clusterAngThresh = node["clusteringAngleThreshold"].as<float>(clusterAngThresh);
        }
        if (node["clusteringDistanceThreshold"]) {
            clusterDistThresh = node["clusteringDistanceThreshold"].as<float>(clusterDistThresh);
        }
        if (node["successRMSEThreshold"]) successRmseThresh = node["successRMSEThreshold"].as<float>(successRmseThresh);

        // Multiplier-based fields (U3M style)
        if (node["inlierThresholdMultiplier"]) {
            inlierThreshMultiplier = node["inlierThresholdMultiplier"].as<float>(inlierThreshMultiplier);
        }
        if (node["clusteringDistanceThresholdMultiplier"]) {
            clusterDistThreshMultiplier = node["clusteringDistanceThresholdMultiplier"].as<float>(
                clusterDistThreshMultiplier);
        }

        // Optional per-dataset mesh resolution (meters)
        if (node["meshResolution"]) meshResolution = node["meshResolution"].as<float>(meshResolution);
    }

    /**
     * @brief Update runtime mesh resolution (meters), typically computed from data.
     */
    void setRuntimeMeshResolution(const float resM) {
        runtimeMeshResolution = resM;
    }

    /**
     * @brief Return the resolution to use for multiplier-based thresholds.
     * Priority: YAML meshResolution > runtimeMeshResolution. 0.0f means "unknown".
     */
    [[nodiscard]] float effectiveResolution() const {
        if (meshResolution > 0.0f) return meshResolution;
        if (runtimeMeshResolution > 0.0f) return runtimeMeshResolution;
        return 0.0f;
    }

    /**
     * @brief Compute the absolute inlier distance threshold in meters.
     * If the dataset provides a multiplier and a resolution is available, use them.
     * Else, fall back to the absolute value (inlierEvaThresh).
     */
    [[nodiscard]] float getActualInlierThreshold() const {
        if (inlierThreshMultiplier > 0.0f) {
            if (const float res = effectiveResolution(); res > 0.0f) return inlierThreshMultiplier * res;
            // Fall back with a warning: keep absolute value if present
            LOG_WARNING("inlierThresholdMultiplier is provided for dataset \"" << datasetName
                << "\" but mesh resolution is unknown. Falling back to inlierThreshold=" << inlierEvaThresh << " m.");
        }
        return inlierEvaThresh;
    }

    /**
     * @brief Compute the absolute clustering distance threshold in meters.
     * If the dataset provides a multiplier and a resolution is available, use them.
     * Else, fall back to the absolute value (clusterDistThresh).
     */
    [[nodiscard]] float getActualClusteringDistanceThreshold() const {
        if (clusterDistThreshMultiplier > 0.0f) {
            if (const float res = effectiveResolution(); res > 0.0f) return clusterDistThreshMultiplier * res;
            // Fall back with a warning: keep absolute value if present
            LOG_WARNING("clusteringDistanceThresholdMultiplier is provided for dataset \"" << datasetName
                << "\" but mesh resolution is unknown. Falling back to clusteringDistanceThreshold="
                << clusterDistThresh << " m.");
        }
        return clusterDistThresh;
    }
};

