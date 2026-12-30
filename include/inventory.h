#pragma once

struct ReplenishmentResult {
    double forecastDemand = 0.0;
    double currentStock = 0.0;
    double suggestedReorder = 0.0;
    bool needsReorder = false;
};

ReplenishmentResult evaluateReplenishment(double forecastDemand, double currentStock);
