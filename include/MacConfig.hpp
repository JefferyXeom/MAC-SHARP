//
// Created by Jeffery_Xeom on 2025/6/30.
//
// Refactored MacConfig.hpp to align with the new config.yaml layout:
// Sections: execution / algorithm / evaluation
// - Preserves backward-compatible field names used across the codebase.
// - C++17, header-only implementation for convenience.
// - Thorough English comments explaining responsibilities and units.
//
// Notes:
//  * All member names use lowerCamelCase.
//  * Threshold units in YAML are already SI (meters/degrees). No unit conversion is applied here.
//  * NSigma must be strictly positive (> 0) — validated at load time.
//  * U3M-style multiplier thresholds are normalized to absolute values on demand.
//    If resolution is required but not available, a warning is printed and a reasonable fallback is used.
//
#pragma once

#include <yaml-cpp/yaml.h>
#include <string>
#include <limits>
#include <map>
#include <vector>
#include <utility>
#include <algorithm>
#include <cctype>

#include "CommonTypes.hpp"  // enums: VarianceMode, ScoreFormula, MacLogLevel; MacLogger; LOG_* macros
#include "MacConfigDataset.hpp"  // dataset config struct + YAML parsing helpers
#include "MacConfigMonitor.hpp"  // monitor enums/config structs + YAML parsing helpers

/**
 * @struct MacConfig
 * @brief The central configuration structure used by the whole pipeline.
 *
 * Compatibility goals:
 *  - Keep the public member names previously used by the code (e.g., sigmaRho, flagSecondOrderGraph, outputPath, etc.).
 *  - Internally align to your new YAML schema: execution / algorithm / evaluation.
 *  - Provide helpers for dataset switching and U3M-style threshold resolution.
 */
struct MacConfig {
    // public:
    // =========================== Execution/Paths ===========================
    // (Backward-compatible member names expected by data loading code.)
    std::string cloudSrcPath; // Source point cloud file path.
    std::string cloudTgtPath; // Target point cloud file path.
    std::string cloudSrcKptPath; // Source keypoint cloud file path.
    std::string cloudTgtKptPath; // Target keypoint cloud file path.
    std::string corresPath; // Correspondence file path (coordinates).
    std::string corresIndexPath; // Correspondence index file path, used for one-to-many matching.
    std::string gtLabelPath; // Ground truth label file path (inliers/outliers).
    std::string gtTfPath; // Ground truth transformation file path.
    std::string outputPath; // Output directory for results and logs.

    // Which dataset to run/evaluate.
    std::string currentDatasetName;

    // System controls
    int desiredThreads = -1; // Number of threads (-1 = all available)
    MacLogLevel logLevel = MacLogLevel::MAC_DEBUG; // console verbosity
    bool flagNoLogs = false; // if true, do not write log file (maps from execution.system.noLogFile)

    // ============================ Algorithm ================================
    // Lidar noise model
    VarianceMode varianceMode = VarianceMode::DYNAMIC;
    float sigmaRho = 0.05f; // meters
    float sigmaTheta = 0.2304f; // degrees (zenith)
    float sigmaPhi = 0.09f; // degrees (azimuth)
    float nSigma = 1.0f; // n sigma for outlier rejection, must be > 0
    // kitti
    // float sigmaRho = 0.05f; // meters
    // float sigmaTheta = 0.0040212385965949353452321835306f; // radius (zenith)
    // float sigmaPhi = 0.00157079632679489661923132169164f; // radius (azimuth)
    // 3DMatch
    // float sigmaRho: 0.012,
    // float sigmaTheta: 0.014,
    // float sigmaPhi: 0.014,


    // Graph construction
    ScoreFormula scoreFormula = ScoreFormula::GAUSSIAN_KERNEL; // Formula used in Graph_construction
    bool flagSecondOrderGraph = false; // Flag to enable second-order graph construction (SC^2)

    // Clique search
    int maxTotalCliqueNum = 10000000;
    int maxCliqueIterations = 5;
    int maxCliqueSize = 15;
    // Clique filtering parameters
    int maxLocalCliqueNum = 11;

    // Hypothesis
    int maxEstimateNum = std::numeric_limits<int>::max(); // Maximum number of hypotheses to process before clustering
    bool flagInstanceEqual = true; // Flag related to instance weighting, used for icp
    std::string metric = "MAE"; // local evaluation metric method

    // Refinement / selection
    bool flagUseIcp = false; // Flag to enable the final ICP refinement step
    bool flagClusterInternalEvaluation = true; // Flag to enable final refinement within best cluster

    // Additional algorithm parameters kept for compatibility
    // TODO: Check this two threshold! They are algorithm related
    float triangularScoreThresh = 0.0f; // used in hypothesis generation
    float threshold = 0.0f; // distance threshold used by some evaluation/refinement helpers

    // ============================= Evaluation ==============================
    // Current dataset resolved config
    DatasetConfig currentDatasetConfig;
    // When false, the entire evaluation pass is skipped:
    // - MacEvaluator::validateFinalTransform is not executed
    // - No evaluation-specific monitor stages are recorded
    // - No metrics (RE/TE/inliers/PRF1) are written
    bool evaluationEnabled = true;
    MonitorConfig monitor;

private:
    // All available datasets parsed from evaluation.datasets
    std::map<std::string, DatasetConfig> availableDatasetConfigs_;

    // --- Dataset Structure ---
    // pending how to use
    std::map<std::string, std::vector<std::string> > datasets;

    // --- Helpers: parsing enum strings ---
    // Noise model related
    static VarianceMode parseVarianceMode(const std::string &modeStr) {
        if (modeStr == "FIXED") return VarianceMode::FIXED;
        if (modeStr == "DYNAMIC") return VarianceMode::DYNAMIC;
        LOG_WARNING("Unknown varianceMode: " << modeStr << ", defaulting to DYNAMIC.");
        return VarianceMode::DYNAMIC;
    }

    static ScoreFormula parseScoreFormula(const std::string &formulaStr) {
        if (formulaStr == "GAUSSIAN_KERNEL") return ScoreFormula::GAUSSIAN_KERNEL;
        if (formulaStr == "QUADRATIC_FALLOFF") return ScoreFormula::QUADRATIC_FALLOFF;
        LOG_WARNING("Unknown scoreFormula: " << formulaStr << ", defaulting to GAUSSIAN_KERNEL.");
        return ScoreFormula::GAUSSIAN_KERNEL;
    }

    // Log level
    static MacLogLevel parseLogLevel(const std::string &levelStr) {
        if (levelStr == "DEBUG") return MacLogLevel::MAC_DEBUG;
        if (levelStr == "INFO") return MacLogLevel::MAC_INFO;
        if (levelStr == "WARNING") return MacLogLevel::MAC_WARNING;
        if (levelStr == "CRITICAL") return MacLogLevel::MAC_CRITICAL;
        if (levelStr == "ERROR") return MacLogLevel::MAC_ERROR;
        LOG_WARNING("Unknown logLevel: " << levelStr << ", defaulting to DEBUG.");
        return MacLogLevel::MAC_DEBUG;
    }
public:
    MacConfig() = default;

    // [Added] Optional: print a concise summary for monitor/evaluation configs.
    void printMonitorAndEvalSummary() const;

    /**
     * @brief Load configuration from YAML file following the new schema.
     *
     * Schema (abridged):
     *   execution:
     *     datasetToRun: "3DMatch"
     *     paths: { cloudSrc, cloudTgt, cloudSrcKpt, cloudTgtKpt, correspondences, corresIndex, output }
     *     system: { desiredThreads, logLevel, noLogFile }
     *   algorithm:
     *     lidarNoiseModel: { varianceMode, sigmaRho, sigmaTheta, sigmaPhi, NSigma, ... }
     *     graph: { scoreFormula, secondOrderGraph }
     *     clique: { maxTotalNum, maxIterations, maxSize, maxLocalNum }
     *     hypothesis: { maxEstimateNum, localEvaluationMetric }
     *     refinement: { useIcp, instanceEqual, clusterInternalEvaluation }
     *   evaluation:
     *     paths: { groundTruthLabels, groundTruthTransform }
     *     datasets:
     *       "<Name>": { thresholds..., [meshResolution], [*Multiplier] }
     */
    void load(const std::string &filename) {
        YAML::Node root;
        try {
            root = YAML::LoadFile(filename);
        } catch (const YAML::Exception &e) {
            LOG_ERROR("YAML parsing error: " << e.what());
            return;
        }

        // -------------------------- execution --------------------------
        if (root["execution"]) {
            const YAML::Node exec = root["execution"];

            // datasetToRun
            if (exec["datasetToRun"]) currentDatasetName = exec["datasetToRun"].as<std::string>();

            // paths
            if (exec["paths"]) {
                const YAML::Node p = exec["paths"];
                if (p["cloudSrc"]) cloudSrcPath = p["cloudSrc"].as<std::string>();
                if (p["cloudTgt"]) cloudTgtPath = p["cloudTgt"].as<std::string>();
                if (p["cloudSrcKpt"]) cloudSrcKptPath = p["cloudSrcKpt"].as<std::string>();
                if (p["cloudTgtKpt"]) cloudTgtKptPath = p["cloudTgtKpt"].as<std::string>();
                if (p["correspondences"]) corresPath = p["correspondences"].as<std::string>();
                if (p["corresIndex"]) corresIndexPath = p["corresIndex"].as<std::string>();
                if (p["output"]) outputPath = p["output"].as<std::string>();
            }

            // system
            if (exec["system"]) {
                const YAML::Node sys = exec["system"];
                desiredThreads = sys["desiredThreads"] ? sys["desiredThreads"].as<int>(desiredThreads) : desiredThreads;
                if (sys["logLevel"]) logLevel = parseLogLevel(sys["logLevel"].as<std::string>());
                flagNoLogs = sys["noLogFile"] ? sys["noLogFile"].as<bool>(flagNoLogs) : flagNoLogs;

                // Apply console log level
                MacLogger::setLevel(logLevel);
            }
        } else {
            LOG_ERROR("Config file has no execution field! Exit.");
            return;
        }

        // -------------------------- algorithm --------------------------
        if (root["algorithm"]) {
            const YAML::Node alg = root["algorithm"];

            // lidarNoiseModel
            if (alg["lidarNoiseModel"]) {
                const YAML::Node ln = alg["lidarNoiseModel"];
                if (ln["varianceMode"]) varianceMode = parseVarianceMode(ln["varianceMode"].as<std::string>());
                sigmaRho = ln["sigmaRho"] ? ln["sigmaRho"].as<float>(sigmaRho) : sigmaRho;
                sigmaTheta = ln["sigmaTheta"] ? ln["sigmaTheta"].as<float>(sigmaTheta) : sigmaTheta;
                sigmaPhi = ln["sigmaPhi"] ? ln["sigmaPhi"].as<float>(sigmaPhi) : sigmaPhi;
                nSigma = ln["NSigma"] ? ln["NSigma"].as<float>(nSigma) : nSigma;

                if (!(nSigma > 0.0f)) {
                    LOG_WARNING(
                        "NSigma must be strictly positive; NSigma=0 would reject all points. Setting to default 1");
                    nSigma = 1.0f;
                }
            }

            // graph
            if (alg["graph"]) {
                const YAML::Node g = alg["graph"];
                if (g["scoreFormula"]) scoreFormula = parseScoreFormula(g["scoreFormula"].as<std::string>());
                flagSecondOrderGraph = g["secondOrderGraph"]
                                           ? g["secondOrderGraph"].as<bool>(flagSecondOrderGraph)
                                           : flagSecondOrderGraph;
            }

            // clique
            if (alg["clique"]) {
                const YAML::Node c = alg["clique"];
                maxTotalCliqueNum = c["maxTotalNum"] ? c["maxTotalNum"].as<int>(maxTotalCliqueNum) : maxTotalCliqueNum;
                maxCliqueIterations = c["maxIterations"]
                                          ? c["maxIterations"].as<int>(maxCliqueIterations)
                                          : maxCliqueIterations;
                maxCliqueSize = c["maxSize"] ? c["maxSize"].as<int>(maxCliqueSize) : maxCliqueSize;
                maxLocalCliqueNum = c["maxLocalNum"] ? c["maxLocalNum"].as<int>(maxLocalCliqueNum) : maxLocalCliqueNum;
            }

            // hypothesis
            if (alg["hypothesis"]) {
                const YAML::Node h = alg["hypothesis"];
                maxEstimateNum = h["maxEstimateNum"] ? h["maxEstimateNum"].as<int>(maxEstimateNum) : maxEstimateNum;
                if (h["localEvaluationMetric"]) metric = h["localEvaluationMetric"].as<std::string>();
            }

            // cluster (waiting to be filled)

            // refinement
            if (alg["refinement"]) {
                const YAML::Node r = alg["refinement"];
                flagUseIcp = r["useIcp"] ? r["useIcp"].as<bool>(flagUseIcp) : flagUseIcp;
                flagInstanceEqual = r["instanceEqual"]
                                        ? r["instanceEqual"].as<bool>(flagInstanceEqual)
                                        : flagInstanceEqual;
                flagClusterInternalEvaluation = r["clusterInternalEvaluation"]
                                                    ? r["clusterInternalEvaluation"].as<bool>(
                                                        flagClusterInternalEvaluation)
                                                    : flagClusterInternalEvaluation;
            }
        } else {
            LOG_WARNING("Config file has no algorithm field, program runs with default parameters");
        }

        // -------------------------- evaluation --------------------------
        if (root["evaluation"]) {
            const YAML::Node eva = root["evaluation"];

            // Ground truth
            if (eva["paths"]) {
                const YAML::Node ep = eva["paths"];
                if (ep["groundTruthLabels"]) gtLabelPath = ep["groundTruthLabels"].as<std::string>();
                if (ep["groundTruthTransform"]) gtTfPath = ep["groundTruthTransform"].as<std::string>();
            }

            // Datasets
            if (eva["datasets"]) {
                for (const auto &kv: eva["datasets"]) {
                    const auto name = kv.first.as<std::string>();
                    DatasetConfig ds;
                    ds.load(kv.second, name);
                    availableDatasetConfigs_[name] = ds;
                }
            }
        } else {
            LOG_INFO("Config has no evaluation field, program runs without evaluation");
        }

        // If a dataset was requested, activate it now.
        if (!currentDatasetName.empty()) {
            switchToDataset(currentDatasetName);
        }

        //
        try {
            // Only set evaluationEnabled if the field is present.
            if (root["evaluation"] && root["evaluation"]["enabled"]) {
                this->evaluationEnabled = true;
            } else {
                this->evaluationEnabled = false;
            }
        } catch (const std::exception &e) {
            LOG_WARNING("Failed to parse evaluation.enabled, fallback to false. Error: " << e.what());
            this->evaluationEnabled = false;
        }

        try {
            monitor.load(root["monitor"]);
        } catch (const std::exception &e) {
            LOG_WARNING("Failed to parse 'monitor' config, fall back to defaults. Error: " << e.what());
            monitor.resetDefaults();
        }
    }

    /**
     * @brief Called by the pipeline after cloud resolution is computed.
     * This allows U3M-style multiplier thresholds to be resolved without special
     * case logic downstream.
     */
    void setRuntimeMeshResolutionForCurrentDataset(const float resM) {
        if (const auto it = availableDatasetConfigs_.find(currentDatasetName); it != availableDatasetConfigs_.end()) {
            it->second.setRuntimeMeshResolution(resM);
            currentDatasetConfig = it->second;
            // Keep "threshold" aligned with the dataset's effective clustering distance.
            threshold = currentDatasetConfig.getActualClusteringDistanceThreshold();
        }
    }

    /**
     * @brief Switch to a given dataset; throws if not present in YAML.
     * Also refreshes "threshold" to the current dataset's effective clustering distance.
     */
    void switchToDataset(const std::string &datasetName) {
        const auto it = availableDatasetConfigs_.find(datasetName);
        if (it == availableDatasetConfigs_.end()) {
            LOG_ERROR("No configuration found for dataset: " + datasetName);
            return;
        }
        currentDatasetName = datasetName;
        currentDatasetConfig = it->second;

        // Keep compatibility: "threshold" is used as a generic distance cutoff by some routines.
        threshold = currentDatasetConfig.getActualClusteringDistanceThreshold();
    }


    // TODO: 理清U3M相关的逻辑，可以暂时不需要U3M相关内容，不特殊化处理，先确保kitti和3dmatch系列能够通用
    // 理清算法流，检查没有使用的或者重复使用的config变量，精简config

    /**
     * @brief Quick helper used by a few places to check U3M-specific paths.
     */
    [[nodiscard]] bool isU3MDataset() const {
        // Compare case-insensitively with "U3M"
        if (currentDatasetName.size() != 3) return false;
        std::string s = currentDatasetName;
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::toupper(c); });
        return s == "U3M";
    }

    /**
     * @brief Get active dataset config (const).
     */
    [[nodiscard]] const DatasetConfig &getCurrentDatasetConfig() const {
        return currentDatasetConfig;
    }

    /**
     * @brief Validate a few essential fields; returns false if any is missing.
     */
    [[nodiscard]] bool validate() const {
        if (cloudSrcPath.empty() || cloudTgtPath.empty() ||
            cloudSrcKptPath.empty() || cloudTgtKptPath.empty() ||
            corresPath.empty() || corresIndexPath.empty() ||
            outputPath.empty()) {
            return false;
        }
        if (currentDatasetName.empty()) return false;
        return true;
    }

    /**
     * @brief List dataset names found in YAML.
     */
    [[nodiscard]] std::vector<std::string> getAvailableDatasets() const {
        std::vector<std::string> names;
        names.reserve(availableDatasetConfigs_.size());
        for (const auto &[fst, snd]: availableDatasetConfigs_) names.push_back(fst);
        return names;
    }
};
