#include "baselines.h"

#include <stdexcept>

std::vector<double> NaiveModel::predict(const std::vector<std::vector<double>>& windows) {
    std::vector<double> predictions;
    predictions.reserve(windows.size());

    for (const std::vector<double>& window : windows) {
        if (window.empty()) {
            throw std::runtime_error("NaiveModel received an empty window");
        }
        predictions.push_back(window.back());
    }

    return predictions;
}

std::vector<double> SeasonalNaiveModel::predict(const std::vector<std::vector<double>>& windows, int period) {
    if (period <= 0) {
        throw std::runtime_error("SeasonalNaiveModel period must be positive");
    }

    std::vector<double> predictions;
    predictions.reserve(windows.size());

    for (const std::vector<double>& window : windows) {
        if (static_cast<int>(window.size()) < period) {
            throw std::runtime_error("SeasonalNaiveModel window is shorter than the period");
        }
        predictions.push_back(window[window.size() - period]);
    }

    return predictions;
}

std::vector<double> ExponentialSmoothingModel::predict(const std::vector<std::vector<double>>& windows, double alpha) {
    if (alpha <= 0.0 || alpha > 1.0) {
        throw std::runtime_error("ExponentialSmoothingModel alpha must be in (0, 1]");
    }

    std::vector<double> predictions;
    predictions.reserve(windows.size());

    for (const std::vector<double>& window : windows) {
        if (window.empty()) {
            throw std::runtime_error("ExponentialSmoothingModel received an empty window");
        }
        double level = window.front();
        for (size_t i = 1; i < window.size(); ++i) {
            level = alpha * window[i] + (1.0 - alpha) * level;
        }
        predictions.push_back(level);
    }

    return predictions;
}
