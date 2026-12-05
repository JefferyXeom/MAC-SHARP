// Std / FS
#include <iostream>
#include <filesystem>
#include <string>
// #include <cstdlib>
#include <chrono>

// PCL
#include <pcl/common/transforms.h>
#include <pcl/registration/icp.h>
// #include <pcl/point_types.h>

// Project headers
#include "MacTimer.hpp"
#include "MacConfig.hpp"
#include "MacData.hpp"
#include "MacGraph.hpp"
#include "MacSharp.hpp"
#include "MacRtHypothesis.hpp"
#include "MacUtils.hpp"
#include "MacMonitor.hpp"
#include "MacEvaluator.hpp"

// ----------------------------------------
// Registration pipeline
// ----------------------------------------

/**
 * @brief
 * The core function for the registration pipeline.
 * This function executes the whole registration process: loads data, constructs graph, computes graph weights, finds maximal cliques,
 * generates RT hypotheses, and performs ICP refinement if enabled.
 * It also manages evaluation and logging.
 * @param macConfig Configuration object containing the settings for the registration process.
 * @param macData Data object containing the point clouds and correspondences.
 * @param macResult Result object where registration outputs will be stored.
 * @param monitor MacMonitor instance for tracking the time and memory usage during the process.
 * @return True if the registration is successful, false otherwise.
 */
bool registration(const MacConfig &macConfig, MacData &macData, MacResult &macResult,
                  MacMonitor& monitor) {
    // Timer class is used for test
    Timer timer;
    timer.clearHistory();
    // Initialize monitor and results
    monitor.enter("registration");
    macResult.reset();

    // -------- load data --------
    {
        monitor.enter("loadData");
        LOG_INFO("================ Loading data... ================");
        if (!macData.loadData(macConfig)) {
            LOG_ERROR("Failed to load all essential data. Exiting registration.");
            monitor.record();
            return false;
        }
        monitor.record();
    }

    // U3M multipliers -> absolute thresholds (no-op for non-U3M)
    const_cast<MacConfig&>(macConfig).setRuntimeMeshResolutionForCurrentDataset(macData.cloudResolution);

    // -------- construct graph --------
    monitor.enter("constructGraph");
    LOG_INFO("================ Constructing graph... ================");
    timer.startTiming("construct graph");
    MacGraph macGraph(macData, macConfig);
    macGraph.build();
    timer.endTiming();
    // [Legacy] moved to MacMonitor
    // monitor.recordStage("constructGraph", timer);
    monitor.record(); // close constructGraph

    // -------- compute graph weights --------
    monitor.enter("computeGraphWeights");
    LOG_INFO("================ Compute graph weights... ================");
    timer.startTiming("compute graph weights");
    macGraph.computeGraphDegree();
    macGraph.calculateTriangularWeights();
    // macGraph.calculateGraphThreshold(); // optional
    timer.endTiming();
    // [Legacy] moved to MacMonitor
    // monitor.recordStage("computeGraphWeights", timer);
    monitor.record();

    macResult.gtInlierNum = macData.gtInlierCount;

    // Evaluation-only: GT inlier ratio
    {
        const float gtInlierRatio = (macData.totalCorresNum > 0)
                                    ? static_cast<float>(macData.gtInlierCount) / static_cast<float>(macData.totalCorresNum)
                                    : 0.0f;
        std::cout << "Ground truth inliers: " << macData.gtInlierCount
                  << "\t total num: "      << macData.totalCorresNum << std::endl;
        std::cout << "Ground truth inlier ratio: " << gtInlierRatio * 100.0f << "%" << std::endl;
    }

    // -------- cliques --------
    monitor.enter("findMaximalCliques");
    LOG_INFO("================ Finding maximal cliques... ================");
    timer.startTiming("find maximal cliques");
    macGraph.findMaximalCliques();
    timer.endTiming();
    // [Legacy] moved to MacMonitor
    // monitor.recordStage("findMaximalCliques", timer);
    monitor.record();

    if (macData.totalCliqueNum == 0) {
        LOG_ERROR("No cliques found in the graph.");
        return false;
    }

    // -------- hypotheses --------
    monitor.enter("generateRtHypotheses");
    LOG_INFO("================ Generate RT hypotheses... ================");
    timer.startTiming("generate RT hypotheses");
    MacRtHypothesis macRtHypothesis(macData, macConfig, macGraph, macResult);
    macRtHypothesis.processGraphResultAndFindBest(macGraph);
    timer.endTiming();
    // [Legacy] moved to MacMonitor
    // monitor.recordStage("generateRtHypotheses", timer);
    monitor.record();

    // Best transform
    Eigen::Matrix4f finalTransform = macRtHypothesis.getBestTransform();

    // -------- optional ICP refine --------
    if (macConfig.flagUseIcp) {
        monitor.enter("icpRefine");
        LOG_INFO("================ ICP refinement (optional)... ================");
        pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
        icp.setInputSource(macData.cloudSrc);
        icp.setInputTarget(macData.cloudTgt);
        icp.setMaximumIterations(50);
        icp.setMaxCorrespondenceDistance(macConfig.threshold > 0.0f ? macConfig.threshold : 0.5f);
        icp.setTransformationEpsilon(1e-8);
        icp.setEuclideanFitnessEpsilon(1e-6);

        pcl::PointCloud<pcl::PointXYZ> aligned;
        pcl::PointCloud<pcl::PointXYZ> srcInit = *macData.cloudSrc;
        pcl::transformPointCloud(srcInit, aligned, finalTransform);

        icp.setInputSource(aligned.makeShared());
        pcl::PointCloud<pcl::PointXYZ> refined;
        icp.align(refined);

        if (icp.hasConverged()) {
            Eigen::Matrix4f icpDelta = icp.getFinalTransformation();
            finalTransform = icpDelta * finalTransform;
            LOG_INFO("ICP converged. Fitness score: " << icp.getFitnessScore());
        } else {
            LOG_WARNING("ICP did not converge. Keeping the pre-ICP best transform.");
        }
        monitor.record();
    }

    // -------- final evaluation --------
    monitor.enter("finalEvaluation");
    bool pass = true;
    if (macConfig.evaluationEnabled)
        pass = MacEvaluator::validateFinalTransform(finalTransform, macData, macConfig, macResult);

    // Total elapsed time for this registration call
    macResult.timeEpoch = static_cast<float>(timer.getTotalElapsedTime());
    monitor.record(); // close "final Evaluation"

    monitor.record(); // close "registration"
    return pass;
}

// Windows UTF-8 + ANSI (VT) console init
#if defined(_WIN32)
#include <windows.h>
static void EnableUtf8AndVTOnWindows() {
    // 1) Switch code page to UTF-8 for input/output
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    // 2) Enable Virtual Terminal Processing for ANSI colors/box-drawing
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    if (hOut != INVALID_HANDLE_VALUE) {
        DWORD mode = 0;
        if (GetConsoleMode(hOut, &mode)) {
            SetConsoleMode(hOut, mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        }
    }
}
#endif

// ----------------------------------------
// main()
// ----------------------------------------
int main(const int argc, char **argv) {
    // Argument check
    if (argc == 1) {
        LOG_ERROR("Not enough arguments provided.");
        LOG_INFO("Usage: " << argv[0] << " <config_file>");
        return -1;
    }
    if (argc > 2) {
        LOG_WARNING("Too many arguments provided. Ignoring the rest.");
    }

    // Enable UTF-8 + VT on Windows
    // There may be terminal character display issue when this is not enable on Windows
#if defined(_WIN32)
    EnableUtf8AndVTOnWindows();
#endif

    // Load configuration
    MacConfig macConfig;
    macConfig.load(argv[1]);
    LOG_INFO("MAC configuration loaded from: " << argv[1]);

    // Early validate (fail fast)
    if (!macConfig.validate()) {
        LOG_ERROR("Configuration is invalid. Please check required paths and datasetToRun in the config file.");
        return -1;
    }

    // Ensure output directory
    if (std::error_code ec; std::filesystem::exists(macConfig.outputPath, ec)) {
        LOG_WARNING("Output directory already exists: " << macConfig.outputPath
                    << ". Existing files may be overwritten."
                    << RESET << std::endl << "Press Enter to continue, or Ctrl+C to exit.");
        std::cin.get();
    } else {
        if (!std::filesystem::create_directory(macConfig.outputPath)) {
            LOG_ERROR("Error creating output directory: " << macConfig.outputPath);
            return -1;
        }
        LOG_INFO("Output directory created: " << macConfig.outputPath);
    }

    // Initialize run monitor (file logger + CSV timings)
    MacMonitor monitor;
    monitor.setProgramStart(std::chrono::high_resolution_clock::now());
    monitor.init(macConfig); // respects noLogFile
    MacMonitor::SetCurrent(&monitor); // for MON_ENTER etc.
    monitor.enter("wholeSession");

    // Threads setting
    settingThreads(macConfig.desiredThreads);

    // Run registration
    MacData macData;
    MacResult macResult;
    const bool isRegistrationSuccessful = registration(macConfig, macData, macResult, monitor);

    // Record and dump time tree
    monitor.record();
    monitor.dumpTimeTree();

    // Final success/failure message
    if (macConfig.evaluationEnabled) {
        if (isRegistrationSuccessful) {
            std::cout << GREEN << "Registration successful" << RESET << std::endl;
        } else {
            std::cout << YELLOW << "Registration failed" << RESET << std::endl;
        }
    }

    // Clean sinks
    monitor.shutdown();
    return isRegistrationSuccessful ? 0 : -1;
}
