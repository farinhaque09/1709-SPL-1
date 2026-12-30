#include "cli.h"

#include <iostream>
#include <stdexcept>

namespace {

std::string requireValue(int& index, int argc, char** argv, const std::string& flag) {
    if (index + 1 >= argc) {
        throw std::invalid_argument(flag + " needs a value");
    }
    index++;
    return argv[index];
}

int parseInt(const std::string& text, const std::string& flag) {
    size_t used = 0;
    int value = 0;
    try {
        value = std::stoi(text, &used);
    } catch (...) {
        throw std::invalid_argument(flag + " expects a whole number, got '" + text + "'");
    }
    if (used != text.size()) {
        throw std::invalid_argument(flag + " expects a whole number, got '" + text + "'");
    }
    return value;
}

double parseDouble(const std::string& text, const std::string& flag) {
    size_t used = 0;
    double value = 0.0;
    try {
        value = std::stod(text, &used);
    } catch (...) {
        throw std::invalid_argument(flag + " expects a number, got '" + text + "'");
    }
    if (used != text.size()) {
        throw std::invalid_argument(flag + " expects a number, got '" + text + "'");
    }
    return value;
}

void requireIntRange(int value, int low, int high, const std::string& name) {
    if (value < low || value > high) {
        throw std::invalid_argument(name + " must be between " + std::to_string(low) +
                                    " and " + std::to_string(high));
    }
}

void requireDoubleRange(double value, double low, double high, const std::string& name) {
    if (value < low || value > high) {
        throw std::invalid_argument(name + " must be between " + std::to_string(low) +
                                    " and " + std::to_string(high));
    }
}

}

Config parseArgs(int argc, char** argv) {
    Config config;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            config.showHelp = true;
        } else if (arg == "--csv") {
            config.csvPath = requireValue(i, argc, argv, arg);
        } else if (arg == "--window") {
            config.windowSize = parseInt(requireValue(i, argc, argv, arg), arg);
        } else if (arg == "--epochs") {
            config.epochs = parseInt(requireValue(i, argc, argv, arg), arg);
        } else if (arg == "--hidden") {
            config.hiddenSize = parseInt(requireValue(i, argc, argv, arg), arg);
        } else if (arg == "--train_ratio") {
            config.trainRatio = parseDouble(requireValue(i, argc, argv, arg), arg);
        } else if (arg == "--val_ratio") {
            config.validationRatio = parseDouble(requireValue(i, argc, argv, arg), arg);
        } else if (arg == "--patience") {
            config.patience = parseInt(requireValue(i, argc, argv, arg), arg);
        } else if (arg == "--lr") {
            config.learningRate = parseDouble(requireValue(i, argc, argv, arg), arg);
        } else if (arg == "--alpha") {
            config.smoothingAlpha = parseDouble(requireValue(i, argc, argv, arg), arg);
        } else if (arg == "--stock") {
            config.currentStock = parseDouble(requireValue(i, argc, argv, arg), arg);
            config.stockProvided = true;
        } else {
            throw std::invalid_argument("unknown option: " + arg);
        }
    }

    return config;
}

void validateConfig(const Config& config) {
    if (config.csvPath.empty()) {
        throw std::invalid_argument("--csv must not be empty");
    }
    requireIntRange(config.windowSize, 7, 365, "--window");
    requireIntRange(config.epochs, 1, 100000, "--epochs");
    requireIntRange(config.hiddenSize, 1, 1024, "--hidden");
    requireDoubleRange(config.trainRatio, 0.1, 0.95, "--train_ratio");
    requireDoubleRange(config.validationRatio, 0.0, 0.5, "--val_ratio");
    requireIntRange(config.patience, 1, 1000, "--patience");
    if (config.learningRate <= 0.0 || config.learningRate > 1.0) {
        throw std::invalid_argument("--lr must be greater than 0 and at most 1");
    }
    if (config.smoothingAlpha <= 0.0 || config.smoothingAlpha > 1.0) {
        throw std::invalid_argument("--alpha must be greater than 0 and at most 1");
    }
    if (config.stockProvided && config.currentStock < 0.0) {
        throw std::invalid_argument("--stock must not be negative");
    }
}

void printHelp() {
    std::cout << "Time-Series Demand Forecasting Using LSTM\n\n";
    std::cout << "Usage: forecast [options]\n\n";
    std::cout << "Options:\n";
    std::cout << "  --csv <path>        input CSV with columns date,sales or date,sales,stock (default data/sales_data.csv)\n";
    std::cout << "  --window <days>     past days used to predict the next day, 7 to 365 (default 14)\n";
    std::cout << "  --epochs <n>        maximum training epochs (default 150)\n";
    std::cout << "  --hidden <n>        hidden layer size of the NN and the LSTM (default 32)\n";
    std::cout << "  --train_ratio <r>   share of windows used for training, 0.1 to 0.95 (default 0.8)\n";
    std::cout << "  --val_ratio <r>     share of training windows kept for early stopping, 0 disables it (default 0.1)\n";
    std::cout << "  --patience <n>      epochs without improvement before training stops (default 20)\n";
    std::cout << "  --lr <rate>         learning rate of the Adam optimizer (default 0.01)\n";
    std::cout << "  --alpha <a>         smoothing factor of the exponential smoothing baseline (default 0.3)\n";
    std::cout << "  --stock <units>     current stock for the replenishment step (needed if the CSV has no stock column)\n";
    std::cout << "  --help, -h          show this message\n";
}
