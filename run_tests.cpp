#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "baselines.h"
#include "cli.h"
#include "csv_utils.h"
#include "inventory.h"
#include "metrics.h"
#include "moving_average.h"
#include "result_writer.h"
#include "scaler.h"
#include "stats.h"
#include "windowing.h"

namespace {

int passedChecks = 0;
int failedChecks = 0;

void check(bool condition, const std::string& name) {
    if (condition) {
        passedChecks++;
    } else {
        failedChecks++;
        std::cout << "FAILED: " << name << "\n";
    }
}

bool nearlyEqual(double a, double b, double tolerance = 1e-4) {
    return std::fabs(a - b) <= tolerance;
}

template <typename Function>
bool throwsError(Function function) {
    try {
        function();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

void writeTextFile(const std::string& path, const std::string& content) {
    std::ofstream file(path);
    file << content;
}

std::string readFirstLine(const std::string& path) {
    std::ifstream file(path);
    std::string line;
    std::getline(file, line);
    return line;
}

Config parseFrom(const std::vector<std::string>& arguments) {
    std::vector<char*> argv;
    for (const std::string& argument : arguments) {
        argv.push_back(const_cast<char*>(argument.c_str()));
    }
    return parseArgs(static_cast<int>(argv.size()), argv.data());
}

void testCsvUtils() {
    std::cout << "csv_utils\n";
    const std::string path = "test_tmp_sales.csv";
    writeTextFile(path,
                  "date,sales,stock\n"
                  "2025-01-01,10.5,100\n"
                  "2025-01-02,abc,100\n"
                  "2025-01-03,20.0\n"
                  "2025-01-04,30.0,90\n"
                  "\n"
                  "2025-01-05,-5,80\n");

    std::vector<SalesRecord> records = loadSalesCSV(path);
    check(records.size() == 3, "malformed rows are skipped");
    check(records[0].date == "2025-01-01", "first date is read");
    check(nearlyEqual(records[0].sales, 10.5), "first sales value is read");
    check(nearlyEqual(records[1].stock, 90.0), "stock value is read");

    int dropped = cleanSalesRecords(records);
    check(dropped == 1, "one negative row is dropped");
    check(records.size() == 2, "two rows remain after cleaning");

    check(throwsError([] { loadSalesCSV("definitely_missing_file.csv"); }), "missing file throws");

    writeTextFile(path, "date,sales,stock\n");
    check(throwsError([&] { loadSalesCSV(path); }), "file without data rows throws");

    writeTextFile(path, "date,sales,stock\r\n2025-01-01,1.5,2.5\r\n");
    std::vector<SalesRecord> windowsEndings = loadSalesCSV(path);
    check(windowsEndings.size() == 1 && nearlyEqual(windowsEndings[0].stock, 2.5), "carriage returns are handled");

    writeTextFile(path,
                  "date,sales\n"
                  "2025-01-01,13\n"
                  "2025-01-02,11\n"
                  "2025-01-03,14,5\n"
                  "2025-01-04,x\n"
                  "2025-01-05,-2\n");
    std::vector<SalesRecord> noStock = loadSalesCSV(path);
    check(noStock.size() == 3, "two-column file skips wrong-length and non-numeric rows");
    check(!noStock[0].hasStock, "two-column file has no stock");
    check(nearlyEqual(noStock[1].sales, 11.0), "two-column sales value is read");
    check(cleanSalesRecords(noStock) == 1 && noStock.size() == 2, "negative sales dropped in a two-column file");

    writeTextFile(path, "date,sales\n2025-01-01,10\n2025-01-02,20\n");
    std::vector<SalesRecord> stockFree = loadSalesCSV(path);
    check(cleanSalesRecords(stockFree) == 0, "missing stock is not treated as negative stock");

    writeTextFile(path, "date,sales,stock,extra\n2025-01-01,1,2,3\n");
    check(throwsError([&] { loadSalesCSV(path); }), "four-column header throws");

    std::remove(path.c_str());
}

void testScaler() {
    std::cout << "scaler\n";
    MinMaxScaler scaler;
    scaler.fit({10.0, 20.0, 30.0});
    check(nearlyEqual(scaler.getMin(), 10.0) && nearlyEqual(scaler.getMax(), 30.0), "min and max are learned");
    check(nearlyEqual(scaler.transformSingle(20.0), 0.5), "middle value scales to 0.5");
    check(nearlyEqual(scaler.transformSingle(10.0), 0.0), "minimum scales to 0");
    check(nearlyEqual(scaler.transformSingle(30.0), 1.0), "maximum scales to 1");
    check(nearlyEqual(scaler.transformSingle(40.0), 1.5), "values above the training range exceed 1");

    std::vector<double> original = {12.0, 18.5, 27.0};
    std::vector<double> restored = scaler.inverseTransform(scaler.transform(original));
    bool roundTrip = true;
    for (size_t i = 0; i < original.size(); ++i) {
        roundTrip = roundTrip && nearlyEqual(original[i], restored[i]);
    }
    check(roundTrip, "transform then inverse restores the values");

    MinMaxScaler flat;
    flat.fit({5.0, 5.0, 5.0});
    check(nearlyEqual(flat.transformSingle(5.0), 0.0), "constant series does not divide by zero");
    check(nearlyEqual(flat.inverseSingle(0.0), 5.0), "constant series is restored");

    MinMaxScaler unfitted;
    check(throwsError([&] { unfitted.transformSingle(1.0); }), "unfitted scaler throws");
    check(throwsError([&] { unfitted.fit({}); }), "fit on empty data throws");
}

void testWindowing() {
    std::cout << "windowing\n";
    std::vector<double> series = {1, 2, 3, 4, 5, 6};
    WindowedDataset dataset = createSlidingWindows(series, 3);
    check(dataset.X.size() == 3, "series of 6 with window 3 gives 3 windows");
    check(dataset.X[0] == std::vector<double>({1, 2, 3}) && nearlyEqual(dataset.y[0], 4), "first window and target");
    check(dataset.X[2] == std::vector<double>({3, 4, 5}) && nearlyEqual(dataset.y[2], 6), "last window and target");
    check(throwsError([&] { createSlidingWindows({1, 2, 3}, 3); }), "series equal to the window throws");
    check(throwsError([&] { createSlidingWindows(series, 0); }), "zero window throws");

    std::vector<double> longSeries;
    for (int i = 1; i <= 13; ++i) {
        longSeries.push_back(i);
    }
    WindowedDataset longDataset = createSlidingWindows(longSeries, 3);
    TrainTestSplit split = trainTestSplit(longDataset, 0.8);
    check(split.train.X.size() == 8 && split.test.X.size() == 2, "10 windows split into 8 and 2");
    check(split.train.y.back() < split.test.y.front(), "test targets come after training targets");
    check(nearlyEqual(split.test.y.back(), 13), "last test target is the last day");
    check(throwsError([&] { trainTestSplit(longDataset, 1.0); }), "ratio of 1 throws");
    check(throwsError([&] { trainTestSplit(longDataset, 0.0); }), "ratio of 0 throws");
}

void testMetrics() {
    std::cout << "metrics\n";
    std::vector<double> actual = {100, 120, 90};
    std::vector<double> predicted = {110, 115, 95};
    check(nearlyEqual(computeMAE(actual, predicted), 6.666667), "MAE of the worked example");
    check(nearlyEqual(computeRMSE(actual, predicted), 7.071068), "RMSE of the worked example");
    check(nearlyEqual(computeMAPE(actual, predicted), 6.574074), "MAPE of the worked example");
    check(computeRMSE(actual, predicted) >= computeMAE(actual, predicted), "RMSE is never below MAE");

    check(nearlyEqual(computeMAE(actual, actual), 0.0), "perfect forecast has zero MAE");
    check(nearlyEqual(computeMAPE({0, 10}, {5, 12}), 20.0), "MAPE skips zero actual values");

    MetricSet all = computeAllMetrics(actual, predicted);
    check(nearlyEqual(all.mae, 6.666667) && nearlyEqual(all.rmse, 7.071068), "computeAllMetrics matches");
    check(throwsError([&] { computeMAE({1, 2}, {1}); }), "different sizes throw");
    check(throwsError([&] { computeRMSE({}, {}); }), "empty input throws");
}

void testBaselines() {
    std::cout << "baselines\n";
    std::vector<std::vector<double>> windows = {{1, 2, 3}, {2, 4, 6}};

    std::vector<double> average = MovingAverageModel::predict(windows);
    check(nearlyEqual(average[0], 2.0) && nearlyEqual(average[1], 4.0), "moving average of each window");
    check(throwsError([] { MovingAverageModel::predict({{}}); }), "moving average rejects an empty window");

    std::vector<double> naive = NaiveModel::predict({{1, 2, 3}, {4, 5, 9}});
    check(nearlyEqual(naive[0], 3.0) && nearlyEqual(naive[1], 9.0), "naive repeats the last value");

    std::vector<double> seasonal = SeasonalNaiveModel::predict({{1, 2, 3, 4}, {5, 6, 7, 8}}, 2);
    check(nearlyEqual(seasonal[0], 3.0) && nearlyEqual(seasonal[1], 7.0), "seasonal naive uses the value one period back");
    check(throwsError([] { SeasonalNaiveModel::predict({{1, 2}}, 3); }), "period longer than the window throws");
    check(throwsError([] { SeasonalNaiveModel::predict({{1, 2}}, 0); }), "zero period throws");

    std::vector<double> smoothed = ExponentialSmoothingModel::predict({{10, 20, 30}}, 0.5);
    check(nearlyEqual(smoothed[0], 22.5), "exponential smoothing with alpha 0.5");
    std::vector<double> lastOnly = ExponentialSmoothingModel::predict({{1, 2, 3}}, 1.0);
    check(nearlyEqual(lastOnly[0], 3.0), "alpha of 1 returns the last value");
    check(throwsError([] { ExponentialSmoothingModel::predict({{1, 2}}, 0.0); }), "alpha of 0 throws");
    check(throwsError([] { ExponentialSmoothingModel::predict({{1, 2}}, 1.5); }), "alpha above 1 throws");
}

void testInventory() {
    std::cout << "inventory\n";
    ReplenishmentResult shortage = evaluateReplenishment(105.0, 70.0);
    check(shortage.needsReorder, "forecast above stock needs a reorder");
    check(nearlyEqual(shortage.suggestedReorder, 35.0), "105 forecast against 70 stock suggests 35 units");

    ReplenishmentResult enough = evaluateReplenishment(50.0, 70.0);
    check(!enough.needsReorder && nearlyEqual(enough.suggestedReorder, 0.0), "enough stock needs no reorder");

    ReplenishmentResult exact = evaluateReplenishment(70.0, 70.0);
    check(!exact.needsReorder, "equal forecast and stock needs no reorder");
}

void testStats() {
    std::cout << "stats\n";
    SeriesStats stats = computeStats({2, 4, 4, 4, 5, 5, 7, 9});
    check(stats.count == 8, "count");
    check(nearlyEqual(stats.mean, 5.0), "mean");
    check(nearlyEqual(stats.stddev, 2.0), "population standard deviation");
    check(nearlyEqual(stats.minValue, 2.0) && nearlyEqual(stats.maxValue, 9.0), "min and max");
    check(throwsError([] { computeStats({}); }), "empty data throws");

    check(weekdayFromDate("2025-01-01") == 3, "2025-01-01 is a Wednesday");
    check(weekdayFromDate("2025-01-04") == 6, "2025-01-04 is a Saturday");
    check(weekdayFromDate("2024-02-29") == 4, "2024-02-29 is a Thursday");
    check(weekdayFromDate("2000-01-01") == 6, "2000-01-01 is a Saturday");
    check(weekdayFromDate("not a date") == -1, "text is not a date");
    check(weekdayFromDate("2025-13-01") == -1, "month 13 is rejected");
    check(weekdayFromDate("2025-1x-01") == -1, "letters inside a date are rejected");
    check(weekdayName(0) == "Sunday" && weekdayName(6) == "Saturday", "weekday names");
    check(weekdayName(9) == "Unknown", "out of range weekday");

    std::vector<SalesRecord> records;
    records.push_back({"2025-01-01", 10.0, 0.0});
    records.push_back({"2025-01-08", 20.0, 0.0});
    records.push_back({"2025-01-04", 30.0, 0.0});
    records.push_back({"broken", 99.0, 0.0});
    std::vector<double> averages = weekdayAverages(records);
    check(nearlyEqual(averages[3], 15.0), "Wednesday average");
    check(nearlyEqual(averages[6], 30.0), "Saturday average");
    check(nearlyEqual(averages[0], 0.0), "weekday without data averages to 0");
}

void testCli() {
    std::cout << "cli\n";
    Config defaults = parseFrom({"forecast"});
    check(defaults.windowSize == 14 && defaults.epochs == 150, "defaults are kept");
    check(!defaults.showHelp, "help is off by default");

    Config custom = parseFrom({"forecast", "--window", "10", "--epochs", "50", "--csv", "x.csv",
                               "--lr", "0.005", "--patience", "5"});
    check(custom.windowSize == 10 && custom.epochs == 50, "integer options are parsed");
    check(custom.csvPath == "x.csv", "csv path is parsed");
    check(nearlyEqual(custom.learningRate, 0.005) && custom.patience == 5, "other options are parsed");

    check(parseFrom({"forecast", "--help"}).showHelp, "--help is recognised");
    check(parseFrom({"forecast", "-h"}).showHelp, "-h is recognised");

    check(throwsError([] { parseFrom({"forecast", "--epochs", "abc"}); }), "text instead of a number throws");
    check(throwsError([] { parseFrom({"forecast", "--epochs", "12abc"}); }), "trailing text is rejected");
    check(throwsError([] { parseFrom({"forecast", "--bogus", "1"}); }), "unknown option throws");
    check(throwsError([] { parseFrom({"forecast", "--window"}); }), "missing value throws");

    check(!throwsError([&] { validateConfig(defaults); }), "default configuration is valid");
    Config shortWindow;
    shortWindow.windowSize = 3;
    check(throwsError([&] { validateConfig(shortWindow); }), "window below 7 is rejected");
    Config badRatio;
    badRatio.trainRatio = 1.5;
    check(throwsError([&] { validateConfig(badRatio); }), "train ratio above 1 is rejected");
    Config badRate;
    badRate.learningRate = 0.0;
    check(throwsError([&] { validateConfig(badRate); }), "zero learning rate is rejected");
    check(!defaults.stockProvided, "stock is not provided by default");
    Config withStock = parseFrom({"forecast", "--stock", "250"});
    check(withStock.stockProvided && nearlyEqual(withStock.currentStock, 250.0), "--stock is parsed");
    Config negativeStock = parseFrom({"forecast", "--stock", "-5"});
    check(throwsError([&] { validateConfig(negativeStock); }), "negative stock is rejected");
    check(throwsError([] { parseFrom({"forecast", "--stock", "many"}); }), "text stock throws");

    Config noValidation;
    noValidation.validationRatio = 0.0;
    check(!throwsError([&] { validateConfig(noValidation); }), "validation ratio 0 disables early stopping");
}

void testResultWriter() {
    std::cout << "result_writer\n";
    const std::string forecastPath = "test_tmp_forecast.csv";
    const std::string metricsPath = "test_tmp_metrics.csv";

    std::vector<NamedSeries> predictions = {{"a", {1.0, 2.0}}, {"b", {3.0, 4.0}}};
    writeForecastResults(forecastPath, {1.5, 2.5}, predictions);
    check(readFirstLine(forecastPath) == "index,actual,a,b", "forecast header lists every model");

    std::vector<NamedSeries> wrongLength = {{"a", {1.0}}};
    check(throwsError([&] { writeForecastResults(forecastPath, {1.5, 2.5}, wrongLength); }), "wrong column length throws");

    std::vector<NamedMetrics> rows = {{"a", computeAllMetrics({1, 2}, {1, 2})}};
    writeMetricsSummary(metricsPath, rows);
    check(readFirstLine(metricsPath) == "model,mae,rmse,mape", "metrics header");
    check(throwsError([&] { writeMetricsSummary("no_such_folder/out.csv", rows); }), "unwritable path throws");

    std::remove(forecastPath.c_str());
    std::remove(metricsPath.c_str());
}

}

int main() {
    testCsvUtils();
    testScaler();
    testWindowing();
    testMetrics();
    testBaselines();
    testInventory();
    testStats();
    testCli();
    testResultWriter();

    std::cout << "\n" << passedChecks << " checks passed, " << failedChecks << " failed\n";
    return failedChecks == 0 ? 0 : 1;
}
