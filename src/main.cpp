#include <torch/torch.h>

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "baselines.h"
#include "cli.h"
#include "csv_utils.h"
#include "inventory.h"
#include "lstm_model.h"
#include "metrics.h"
#include "moving_average.h"
#include "result_writer.h"
#include "scaler.h"
#include "simple_nn.h"
#include "stats.h"
#include "windowing.h"

torch::Tensor windowsToNNTensor(const std::vector<std::vector<double>>& windows) {
    int64_t rows = static_cast<int64_t>(windows.size());
    int64_t cols = static_cast<int64_t>(windows.empty() ? 0 : windows[0].size());
    torch::Tensor tensor = torch::empty({rows, cols}, torch::kFloat32);
    auto accessor = tensor.accessor<float, 2>();
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            accessor[i][j] = static_cast<float>(windows[i][j]);
        }
    }
    return tensor;
}

torch::Tensor windowsToLSTMTensor(const std::vector<std::vector<double>>& windows) {
    int64_t rows = static_cast<int64_t>(windows.size());
    int64_t seqLen = static_cast<int64_t>(windows.empty() ? 0 : windows[0].size());
    torch::Tensor tensor = torch::empty({rows, seqLen, 1}, torch::kFloat32);
    auto accessor = tensor.accessor<float, 3>();
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < seqLen; ++j) {
            accessor[i][j][0] = static_cast<float>(windows[i][j]);
        }
    }
    return tensor;
}

torch::Tensor targetsToTensor(const std::vector<double>& targets) {
    int64_t rows = static_cast<int64_t>(targets.size());
    torch::Tensor tensor = torch::empty({rows, 1}, torch::kFloat32);
    auto accessor = tensor.accessor<float, 2>();
    for (int64_t i = 0; i < rows; ++i) {
        accessor[i][0] = static_cast<float>(targets[i]);
    }
    return tensor;
}

void printMetricsTable(const std::vector<NamedMetrics>& rows) {
    std::cout << std::fixed << std::setprecision(2);
    std::cout << std::left << std::setw(20) << "Model" << std::right
              << std::setw(10) << "MAE" << std::setw(10) << "RMSE" << std::setw(10) << "MAPE" << "\n";
    for (const NamedMetrics& row : rows) {
        std::cout << std::left << std::setw(20) << row.name << std::right
                  << std::setw(10) << row.metrics.mae
                  << std::setw(10) << row.metrics.rmse
                  << std::setw(9) << row.metrics.mape << "%\n";
    }

    const NamedMetrics* best = &rows.front();
    for (const NamedMetrics& row : rows) {
        if (row.metrics.rmse < best->metrics.rmse) {
            best = &row;
        }
    }
    std::cout << "\nBest model by RMSE: " << best->name << "\n";
}

int runPipeline(const Config& config) {
    torch::manual_seed(42);

    std::cout << "Loading data from " << config.csvPath << "\n";
    std::vector<SalesRecord> records = loadSalesCSV(config.csvPath);
    int dropped = cleanSalesRecords(records);
    std::cout << "Loaded " << records.size() << " rows (" << dropped << " dropped during cleaning)\n\n";

    double currentStock = 0.0;
    if (config.stockProvided) {
        currentStock = config.currentStock;
    } else if (records.back().hasStock) {
        currentStock = records.back().stock;
    } else {
        throw std::runtime_error("The dataset has no stock column, so pass the current stock with --stock <units>");
    }

    printDataSummary(records);

    std::vector<double> salesSeries;
    salesSeries.reserve(records.size());
    for (const SalesRecord& r : records) {
        salesSeries.push_back(r.sales);
    }

    int trainCutoff = static_cast<int>(salesSeries.size() * config.trainRatio);
    std::vector<double> trainPortionRaw(salesSeries.begin(), salesSeries.begin() + trainCutoff);

    MinMaxScaler scaler;
    scaler.fit(trainPortionRaw);
    std::vector<double> scaledSeries = scaler.transform(salesSeries);

    WindowedDataset windowed = createSlidingWindows(scaledSeries, config.windowSize);
    TrainTestSplit split = trainTestSplit(windowed, config.trainRatio);

    WindowedDataset fitData = split.train;
    WindowedDataset validationData;
    if (config.validationRatio > 0.0) {
        TrainTestSplit inner = trainTestSplit(split.train, 1.0 - config.validationRatio);
        fitData = inner.train;
        validationData = inner.test;
    }

    std::cout << "\nTraining windows: " << fitData.X.size()
              << " | Validation windows: " << validationData.X.size()
              << " | Testing windows: " << split.test.X.size() << "\n";

    torch::Tensor yFit = targetsToTensor(fitData.y);
    torch::Tensor yValidation = targetsToTensor(validationData.y);

    torch::Tensor xFitNN = windowsToNNTensor(fitData.X);
    torch::Tensor xValidationNN = windowsToNNTensor(validationData.X);
    torch::Tensor xTestNN = windowsToNNTensor(split.test.X);

    torch::Tensor xFitLSTM = windowsToLSTMTensor(fitData.X);
    torch::Tensor xValidationLSTM = windowsToLSTMTensor(validationData.X);
    torch::Tensor xTestLSTM = windowsToLSTMTensor(split.test.X);

    std::cout << "\nTraining Basic Neural Network baseline\n";
    SimpleNN simpleNN(config.windowSize, config.hiddenSize);
    trainSimpleNN(simpleNN, xFitNN, yFit, xValidationNN, yValidation,
                  config.epochs, config.learningRate, config.patience);

    std::cout << "\nTraining LSTM model\n";
    LSTMModel lstmModel(1, config.hiddenSize, 1);
    trainLSTM(lstmModel, xFitLSTM, yFit, xValidationLSTM, yValidation,
              config.epochs, config.learningRate, config.patience);

    std::vector<double> actualReal = scaler.inverseTransform(split.test.y);

    std::vector<NamedSeries> predictions;
    predictions.push_back({"naive", scaler.inverseTransform(NaiveModel::predict(split.test.X))});
    predictions.push_back({"seasonal_naive", scaler.inverseTransform(SeasonalNaiveModel::predict(split.test.X, 7))});
    predictions.push_back({"exp_smoothing", scaler.inverseTransform(
        ExponentialSmoothingModel::predict(split.test.X, config.smoothingAlpha))});
    predictions.push_back({"moving_average", scaler.inverseTransform(MovingAverageModel::predict(split.test.X))});
    predictions.push_back({"basic_nn", scaler.inverseTransform(predictSimpleNN(simpleNN, xTestNN))});
    predictions.push_back({"lstm", scaler.inverseTransform(predictLSTM(lstmModel, xTestLSTM))});

    std::vector<NamedMetrics> metrics;
    for (const NamedSeries& series : predictions) {
        metrics.push_back({series.name, computeAllMetrics(actualReal, series.values)});
    }

    std::cout << "\nResults on the test set\n";
    printMetricsTable(metrics);

    std::filesystem::create_directories("results");
    writeForecastResults("results/forecast_results.csv", actualReal, predictions);
    writeMetricsSummary("results/metrics_summary.csv", metrics);

    std::vector<double> lastWindowRaw(salesSeries.end() - config.windowSize, salesSeries.end());
    std::vector<double> lastWindowScaled = scaler.transform(lastWindowRaw);
    torch::Tensor lastWindowTensor = windowsToLSTMTensor({lastWindowScaled});
    std::vector<double> nextDemandScaled = predictLSTM(lstmModel, lastWindowTensor);
    double nextDemandReal = scaler.inverseSingle(nextDemandScaled[0]);

    ReplenishmentResult replenishment = evaluateReplenishment(nextDemandReal, currentStock);

    std::cout << "\nNext-period forecasted demand: " << replenishment.forecastDemand << " units\n";
    std::cout << "Current stock: " << replenishment.currentStock << " units\n";
    if (replenishment.needsReorder) {
        std::cout << "Replenishment needed: order approximately "
                  << replenishment.suggestedReorder << " more units\n";
    } else {
        std::cout << "No replenishment needed at this time\n";
    }

    std::cout << "\nResults written to results/forecast_results.csv and results/metrics_summary.csv\n";
    return 0;
}

int main(int argc, char** argv) {
    try {
        Config config = parseArgs(argc, argv);
        if (config.showHelp) {
            printHelp();
            return 0;
        }
        validateConfig(config);
        return runPipeline(config);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        std::cerr << "Run with --help to see the available options.\n";
        return 1;
    }
}
