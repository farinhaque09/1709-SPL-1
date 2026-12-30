#pragma once

#include <string>

struct Config {
    std::string csvPath = "data/sales_data.csv";
    int windowSize = 14;
    int epochs = 150;
    int hiddenSize = 32;
    double trainRatio = 0.8;
    double validationRatio = 0.1;
    int patience = 20;
    double learningRate = 0.01;
    double smoothingAlpha = 0.3;
    double currentStock = 0.0;
    bool stockProvided = false;
    bool showHelp = false;
};

Config parseArgs(int argc, char** argv);
void validateConfig(const Config& config);
void printHelp();
