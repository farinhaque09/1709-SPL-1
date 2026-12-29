#include "inventory.h"

#include <algorithm>

ReplenishmentResult evaluateReplenishment(double forecastDemand, double currentStock) {
    ReplenishmentResult result;
    result.forecastDemand = forecastDemand;
    result.currentStock = currentStock;

    double gap = forecastDemand - currentStock;
    result.suggestedReorder = std::max(0.0, gap);
    result.needsReorder = gap > 0.0;

    return result;
}
