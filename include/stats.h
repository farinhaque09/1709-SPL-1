#pragma once

#include <string>
#include <vector>

#include "csv_utils.h"

struct SeriesStats {
    int count = 0;
    double mean = 0.0;
    double stddev = 0.0;
    double minValue = 0.0;
    double maxValue = 0.0;
};

SeriesStats computeStats(const std::vector<double>& data);
int weekdayFromDate(const std::string& date);
std::string weekdayName(int weekday);
std::vector<double> weekdayAverages(const std::vector<SalesRecord>& records);
void printDataSummary(const std::vector<SalesRecord>& records);
