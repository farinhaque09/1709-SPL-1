#include "result_writer.h"

#include <fstream>
#include <stdexcept>

void writeForecastResults(const std::string& path,
                          const std::vector<double>& actual,
                          const std::vector<NamedSeries>& predictions) {
    std::ofstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file for writing: " + path);
    }

    for (const NamedSeries& series : predictions) {
        if (series.values.size() != actual.size()) {
            throw std::runtime_error("Prediction column has the wrong length: " + series.name);
        }
    }

    file << "index,actual";
    for (const NamedSeries& series : predictions) {
        file << "," << series.name;
    }
    file << "\n";

    for (size_t i = 0; i < actual.size(); ++i) {
        file << i << "," << actual[i];
        for (const NamedSeries& series : predictions) {
            file << "," << series.values[i];
        }
        file << "\n";
    }
}

void writeMetricsSummary(const std::string& path, const std::vector<NamedMetrics>& rows) {
    std::ofstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file for writing: " + path);
    }

    file << "model,mae,rmse,mape\n";
    for (const NamedMetrics& row : rows) {
        file << row.name << "," << row.metrics.mae << ","
             << row.metrics.rmse << "," << row.metrics.mape << "\n";
    }
}
