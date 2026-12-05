//
// Created by Jeffery_Xeom on 2026/2/13.
// Project: MAC_SHARP
// File: MacMonitorConfig.hpp
//
// Monitor configuration types + YAML parsing helpers.
//
#pragma once

#include <yaml-cpp/yaml.h>
#include <string>
#include <algorithm>
#include <cctype>

// ==============================
// Monitor configuration
// ==============================

/** Granularity levels for performance logging.
 *  CORE: only key/top-level stages;
 *  ALL : every stage recorded (fine-grained).
 */
enum class MonitorGranularity { CORE, ALL };

/** Metric-writing strategy for stage notes (CSV "note" column).
 *  OFF : never write metrics (time/memory only).
 *  AUTO: write metrics only when evaluation. enabled==true.
 *  ALL : always write metrics regardless of evaluation flag.
 */
enum class MonitorMetrics { OFF, AUTO, ALL };

/** Charset for the ASCII tree printed at the end. */
enum class MonitorTreeCharset { UNICODE, ASCII };

namespace MonitorConfigDetail {
inline std::string toLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

inline MonitorGranularity parseGranularity(const std::string &v, const MonitorGranularity defVal) {
    const auto s = toLower(v);
    if (s == "core") return MonitorGranularity::CORE;
    if (s == "all") return MonitorGranularity::ALL;
    return defVal;
}

inline MonitorMetrics parseMetrics(const std::string &v, MonitorMetrics defVal) {
    const auto s = toLower(v);
    if (s == "off") return MonitorMetrics::OFF;
    if (s == "auto") return MonitorMetrics::AUTO;
    if (s == "all") return MonitorMetrics::ALL;
    return defVal;
}

inline MonitorTreeCharset parseCharset(const std::string &v, MonitorTreeCharset defVal) {
    const auto s = toLower(v);
    if (s == "unicode") return MonitorTreeCharset::UNICODE;
    if (s == "ascii") return MonitorTreeCharset::ASCII;
    return defVal;
}
} // namespace MonitorConfigDetail

/** Sub-config for the time-tree (hierarchical timing summary). */
struct MonitorTimeTreeConfig {
    bool enabled = true; // print time-tree summary at the end
    MonitorTreeCharset charset = MonitorTreeCharset::UNICODE;
    bool showMemory = true; // show RSS/PeakRSS on each node
    bool showNotes = true; // append a short note snippet per node
    int maxDepth = -1; // -1 means no limit

    void load(const YAML::Node &t) {
        if (!t) return;
        if (t["enabled"]) enabled = t["enabled"].as<bool>(enabled);
        if (t["charset"]) {
            auto cs = t["charset"].as<std::string>("unicode");
            charset = MonitorConfigDetail::parseCharset(cs, charset);
        }
        if (t["showMemory"]) showMemory = t["showMemory"].as<bool>(showMemory);
        if (t["showNotes"]) showNotes = t["showNotes"].as<bool>(showNotes);
        if (t["maxDepth"]) maxDepth = t["maxDepth"].as<int>(maxDepth);
    }
};

// [Added] Summary printing control (start-of-run config dump)
struct MonitorSummaryConfig {
    bool enabled = true; // when false, skip printing the summary banner

    void load(const YAML::Node &s) {
        if (!s) return;
        if (s["enabled"]) enabled = s["enabled"].as<bool>(enabled);
    }
};

/** Global monitor configuration. */
struct MonitorConfig {
    bool enabled = true; // master switch for monitoring
    MonitorGranularity granularity = MonitorGranularity::CORE;
    MonitorMetrics metrics = MonitorMetrics::AUTO;
    int coreDepth = 2; // only used when granularity==CORE
    MonitorTimeTreeConfig timeTree; // nested config
    MonitorSummaryConfig summary; // [Added]

    void resetDefaults() {
        enabled = true;
        granularity = MonitorGranularity::CORE;
        metrics = MonitorMetrics::AUTO;
        coreDepth = 2;
        timeTree = MonitorTimeTreeConfig{};
        summary = MonitorSummaryConfig{};
    }

    void load(const YAML::Node &m) {
        if (!m) {
            resetDefaults();
            return;
        }

        if (m["enabled"]) {
            enabled = m["enabled"].as<bool>(enabled);
        } else {
            enabled = true;
        }

        if (m["granularity"]) {
            auto gStr = m["granularity"].as<std::string>("core");
            granularity = MonitorConfigDetail::parseGranularity(gStr, MonitorGranularity::CORE);
        } else {
            granularity = MonitorGranularity::CORE;
        }

        if (m["metrics"]) {
            auto ms = m["metrics"].as<std::string>("auto");
            metrics = MonitorConfigDetail::parseMetrics(ms, MonitorMetrics::AUTO);
        } else {
            metrics = MonitorMetrics::AUTO;
        }

        if (m["coreDepth"]) {
            coreDepth = std::max(0, m["coreDepth"].as<int>(coreDepth));
        } else {
            coreDepth = 2;
        }

        if (m["timeTree"]) {
            timeTree.load(m["timeTree"]);
        } else {
            timeTree = MonitorTimeTreeConfig{};
        }

        if (m["summary"]) {
            summary.load(m["summary"]);
        } else {
            summary = MonitorSummaryConfig{};
        }
    }
};

