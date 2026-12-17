#include <torch/torch.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "baselines.h"
#include "csv_utils.h"
#include "lstm_model.h"
#include "metrics.h"
#include "moving_average.h"
#include "scaler.h"
#include "simple_nn.h"
#include "stats.h"
#include "windowing.h"

struct Config {
    std::string csvPath = "data/sales_data.csv";
    int windowSize = 14;
    double trainRatio = 0.8;
    double validationRatio = 0.1;
    int epochs = 150;
    int hiddenSize = 32;
    double learningRate = 0.01;
    int patience = 20;
    double alpha = 0.3;
    int previewRows = 5;
};

struct ModelResult {
    std::string name;
    std::vector<double> predictions;
    MetricSet metrics;
};

Config parseArgs(int argc, char** argv) {
    Config config;
    for (int i = 1; i + 1 < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--csv") {
            config.csvPath = argv[++i];
        } else if (arg == "--window") {
            config.windowSize = std::stoi(argv[++i]);
        } else if (arg == "--train_ratio") {
            config.trainRatio = std::stod(argv[++i]);
        } else if (arg == "--val_ratio") {
            config.validationRatio = std::stod(argv[++i]);
        } else if (arg == "--epochs") {
            config.epochs = std::stoi(argv[++i]);
        } else if (arg == "--hidden") {
            config.hiddenSize = std::stoi(argv[++i]);
        } else if (arg == "--lr") {
            config.learningRate = std::stod(argv[++i]);
        } else if (arg == "--patience") {
            config.patience = std::stoi(argv[++i]);
        } else if (arg == "--alpha") {
            config.alpha = std::stod(argv[++i]);
        } else if (arg == "--preview") {
            config.previewRows = std::stoi(argv[++i]);
        }
    }
    return config;
}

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

void printLine() {
    std::cout << "------------------------------------------------------------\n";
}

void printHistory(const std::string& name, const TrainingHistory& history) {
    std::cout << std::setprecision(5);
    std::cout << "    " << name << ": epochs run " << history.epochsRun
              << " | best epoch " << history.bestEpoch
              << " | stopped early: " << (history.stoppedEarly ? "yes" : "no") << "\n";
    std::cout << "    " << name << ": first training loss " << history.trainLoss.front()
              << " | last training loss " << history.trainLoss.back();
    if (!history.validationLoss.empty()) {
        double best = *std::min_element(history.validationLoss.begin(), history.validationLoss.end());
        std::cout << " | best validation loss " << best;
    }
    std::cout << "\n";
    std::cout << std::setprecision(2);
}

int main(int argc, char** argv) {
    try {
        Config config = parseArgs(argc, argv);
        torch::manual_seed(42);

        std::cout << "Time-Series Demand Forecasting Using LSTM - progress demo (LSTM and baselines)\n";
        printLine();

        std::cout << "[1] Loading, cleaning and summarising " << config.csvPath << "\n";
        std::vector<SalesRecord> records = loadSalesCSV(config.csvPath);
        int dropped = cleanSalesRecords(records);
        std::cout << "    rows remaining: " << records.size() << " (" << dropped << " dropped)\n\n";
        printDataSummary(records);
        std::cout << std::fixed << std::setprecision(2);

        std::vector<double> salesSeries;
        salesSeries.reserve(records.size());
        for (const SalesRecord& r : records) {
            salesSeries.push_back(r.sales);
        }

        std::cout << "\n[2] Scaling, windows and splits (window = " << config.windowSize << " days)\n";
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
        std::cout << "    training: " << fitData.X.size()
                  << " | validation: " << validationData.X.size()
                  << " | testing: " << split.test.X.size() << "\n";

        std::vector<double> actualReal = scaler.inverseTransform(split.test.y);
        std::vector<ModelResult> results;

        std::cout << "\n[3] Classical baselines\n";
        results.push_back({"Naive", scaler.inverseTransform(NaiveModel::predict(split.test.X)), {}});
        results.push_back({"SeasonalNaive", scaler.inverseTransform(SeasonalNaiveModel::predict(split.test.X, 7)), {}});
        results.push_back({"ExpSmoothing", scaler.inverseTransform(
            ExponentialSmoothingModel::predict(split.test.X, config.alpha)), {}});
        results.push_back({"MovingAvg", scaler.inverseTransform(MovingAverageModel::predict(split.test.X)), {}});
        std::cout << "    Naive, Seasonal Naive (7 days), Exponential Smoothing (alpha "
                  << config.alpha << "), Moving Average done\n";

        torch::Tensor yFit = targetsToTensor(fitData.y);
        torch::Tensor yValidation = targetsToTensor(validationData.y);

        std::cout << "\n[4] Training the Basic Neural Network\n";
        SimpleNN simpleNN(config.windowSize, config.hiddenSize);
        TrainingHistory nnHistory = trainSimpleNN(simpleNN, windowsToNNTensor(fitData.X), yFit,
                                                  windowsToNNTensor(validationData.X), yValidation,
                                                  config.epochs, config.learningRate, config.patience);
        printHistory("Basic NN", nnHistory);
        results.push_back({"BasicNN", scaler.inverseTransform(
            predictSimpleNN(simpleNN, windowsToNNTensor(split.test.X))), {}});

        std::cout << "\n[5] Training the LSTM (1 input per day, " << config.hiddenSize
                  << " hidden units, 1 layer)\n";
        LSTMModel lstmModel(1, config.hiddenSize, 1);
        TrainingHistory lstmHistory = trainLSTM(lstmModel, windowsToLSTMTensor(fitData.X), yFit,
                                                windowsToLSTMTensor(validationData.X), yValidation,
                                                config.epochs, config.learningRate, config.patience);
        printHistory("LSTM", lstmHistory);
        results.push_back({"LSTM", scaler.inverseTransform(
            predictLSTM(lstmModel, windowsToLSTMTensor(split.test.X))), {}});

        std::cout << "\n[6] First test days (real units)\n";
        int preview = std::min(config.previewRows, static_cast<int>(actualReal.size()));
        std::cout << "    " << std::setw(6) << "test#" << std::setw(10) << "actual"
                  << std::setw(12) << "MovingAvg" << std::setw(10) << "BasicNN" << std::setw(10) << "LSTM" << "\n";
        for (int i = 0; i < preview; ++i) {
            std::cout << "    " << std::setw(6) << i << std::setw(10) << actualReal[i]
                      << std::setw(12) << results[3].predictions[i]
                      << std::setw(10) << results[4].predictions[i]
                      << std::setw(10) << results[5].predictions[i] << "\n";
        }

        std::cout << "\n[7] Evaluation on the test set\n";
        for (ModelResult& result : results) {
            result.metrics = computeAllMetrics(actualReal, result.predictions);
        }
        std::cout << "    " << std::left << std::setw(16) << "Model" << std::right
                  << std::setw(10) << "MAE" << std::setw(10) << "RMSE" << std::setw(10) << "MAPE" << "\n";
        const ModelResult* best = &results.front();
        for (const ModelResult& result : results) {
            std::cout << "    " << std::left << std::setw(16) << result.name << std::right
                      << std::setw(10) << result.metrics.mae << std::setw(10) << result.metrics.rmse
                      << std::setw(9) << result.metrics.mape << "%\n";
            if (result.metrics.rmse < best->metrics.rmse) {
                best = &result;
            }
        }
        std::cout << "\n    Best model by RMSE: " << best->name << "\n";

        printLine();
        std::cout << "Completed so far: data pipeline, statistics, five baselines, LSTM, early stopping.\n";
        std::cout << "Next: command-line options, replenishment logic, result export, unit tests.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}
