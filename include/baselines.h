#pragma once

#include <vector>

class NaiveModel {
public:
    static std::vector<double> predict(const std::vector<std::vector<double>>& windows);
};

class SeasonalNaiveModel {
public:
    static std::vector<double> predict(const std::vector<std::vector<double>>& windows, int period);
};

class ExponentialSmoothingModel {
public:
    static std::vector<double> predict(const std::vector<std::vector<double>>& windows, double alpha);
};
