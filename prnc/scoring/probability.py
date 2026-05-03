"""
Probabilistic inventory exposure calculations.

Uses the normal CDF to estimate the probability that demand during a
replenishment lead-time exceeds available stock (i.e., a stockout).
"""

import math


def _normal_cdf(x: float) -> float:
    """
    Approximation of the standard normal CDF using the Abramowitz & Stegun
    rational approximation (error < 7.5e-8).
    """
    if x < -8.0:
        return 0.0
    if x > 8.0:
        return 1.0

    sign = 1 if x >= 0 else -1
    x = abs(x)

    t = 1.0 / (1.0 + 0.2316419 * x)
    d = 0.3989422804014327  # 1 / sqrt(2π)
    poly = (
        t * (0.319381530
        + t * (-0.356563782
        + t * (1.781477937
        + t * (-1.821255978
        + t * 1.330274429))))
    )
    cdf_positive = 1.0 - d * math.exp(-0.5 * x * x) * poly
    return 0.5 + sign * (cdf_positive - 0.5)


def stockout_probability(
    days_of_cover: float,
    lead_time_days: float,
    demand_std: float = 12.0,
    mean_daily_demand: float = 50.0,
) -> float:
    """
    Estimate the probability of a stockout during the replenishment window.

    Parameters
    ----------
    days_of_cover : float
        Current inventory expressed as days of average demand.
    lead_time_days : float
        Expected replenishment lead time in days.
    demand_std : float
        Standard deviation of daily demand.
    mean_daily_demand : float
        Average units consumed per day.

    Returns
    -------
    float
        Probability in [0, 1] that demand exceeds available stock before
        replenishment arrives.

    Model
    -----
    Total demand during lead-time ~ N(μ·L, σ²·L)
    Available stock = days_of_cover × mean_daily_demand
    P(stockout) = P(demand > stock) = 1 - Φ((stock - μL) / (σ√L))
    """
    if lead_time_days <= 0:
        return 0.0
    if demand_std <= 0:
        # With zero variance, stockout is deterministic:
        # if cover < lead-time then guaranteed stockout, else zero
        return 1.0 if days_of_cover < lead_time_days else 0.0

    available_stock = days_of_cover * mean_daily_demand
    expected_demand = mean_daily_demand * lead_time_days
    demand_sd = math.sqrt((demand_std ** 2) * lead_time_days)

    z = (available_stock - expected_demand) / demand_sd
    return 1.0 - _normal_cdf(z)
