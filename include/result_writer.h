#pragma once

#include <string>
#include <vector>

#include "metrics.h"

struct NamedSeries {
    std::string name;
    std::vector<double> values;
};

struct NamedMetrics {
    std::string name;
    MetricSet metrics;
};

void writeForecastResults(const std::string& path,
                          const std::vector<double>& actual,
                          const std::vector<NamedSeries>& predictions);
void writeMetricsSummary(const std::string& path, const std::vector<NamedMetrics>& rows);
