#include "stats.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

SeriesStats computeStats(const std::vector<double>& data) {
    if (data.empty()) {
        throw std::runtime_error("computeStats called with empty data");
    }

    SeriesStats stats;
    stats.count = static_cast<int>(data.size());

    double sum = 0.0;
    for (double v : data) {
        sum += v;
    }
    stats.mean = sum / static_cast<double>(data.size());

    double squaredDistance = 0.0;
    for (double v : data) {
        double diff = v - stats.mean;
        squaredDistance += diff * diff;
    }
    stats.stddev = std::sqrt(squaredDistance / static_cast<double>(data.size()));

    auto extremes = std::minmax_element(data.begin(), data.end());
    stats.minValue = *extremes.first;
    stats.maxValue = *extremes.second;

    return stats;
}

int weekdayFromDate(const std::string& date) {
    if (date.size() != 10 || date[4] != '-' || date[7] != '-') {
        return -1;
    }
    for (size_t i = 0; i < date.size(); ++i) {
        if (i == 4 || i == 7) {
            continue;
        }
        if (!std::isdigit(static_cast<unsigned char>(date[i]))) {
            return -1;
        }
    }

    int year = std::stoi(date.substr(0, 4));
    int month = std::stoi(date.substr(5, 2));
    int day = std::stoi(date.substr(8, 2));
    if (month < 1 || month > 12 || day < 1 || day > 31) {
        return -1;
    }

    static const int offsets[] = {0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4};
    if (month < 3) {
        year -= 1;
    }
    return (year + year / 4 - year / 100 + year / 400 + offsets[month - 1] + day) % 7;
}

std::string weekdayName(int weekday) {
    static const char* names[] = {"Sunday", "Monday", "Tuesday", "Wednesday",
                                   "Thursday", "Friday", "Saturday"};
    if (weekday < 0 || weekday > 6) {
        return "Unknown";
    }
    return names[weekday];
}

std::vector<double> weekdayAverages(const std::vector<SalesRecord>& records) {
    std::vector<double> sums(7, 0.0);
    std::vector<int> counts(7, 0);

    for (const SalesRecord& record : records) {
        int weekday = weekdayFromDate(record.date);
        if (weekday < 0) {
            continue;
        }
        sums[weekday] += record.sales;
        counts[weekday]++;
    }

    std::vector<double> averages(7, 0.0);
    for (int day = 0; day < 7; ++day) {
        if (counts[day] > 0) {
            averages[day] = sums[day] / counts[day];
        }
    }
    return averages;
}

void printDataSummary(const std::vector<SalesRecord>& records) {
    std::vector<double> sales;
    std::vector<double> stock;
    sales.reserve(records.size());
    stock.reserve(records.size());
    for (const SalesRecord& record : records) {
        sales.push_back(record.sales);
        if (record.hasStock) {
            stock.push_back(record.stock);
        }
    }

    SeriesStats salesStats = computeStats(sales);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Data summary\n";
    std::cout << "  period : " << records.front().date << " to " << records.back().date
              << " (" << records.size() << " days)\n";
    std::cout << "  sales  : mean " << salesStats.mean << " | std " << salesStats.stddev
              << " | min " << salesStats.minValue << " | max " << salesStats.maxValue << "\n";
    if (!stock.empty()) {
        SeriesStats stockStats = computeStats(stock);
        std::cout << "  stock  : mean " << stockStats.mean << " | std " << stockStats.stddev
                  << " | min " << stockStats.minValue << " | max " << stockStats.maxValue << "\n";
    } else {
        std::cout << "  stock  : not in the dataset (use --stock for the current stock)\n";
    }

    std::vector<double> averages = weekdayAverages(records);
    std::cout << "  average sales per weekday:\n";
    for (int day = 1; day <= 7; ++day) {
        int weekday = day % 7;
        std::cout << "    " << std::left << std::setw(10) << weekdayName(weekday)
                  << std::right << std::setw(8) << averages[weekday] << "\n";
    }
}
