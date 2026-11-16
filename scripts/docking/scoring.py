"""Scoring formulas shared across docking backends."""
import math


def delta_g_to_pkd(delta_g, temperature_c):
    kelvin = float(temperature_c) + 273.15
    if kelvin <= 0:
        raise ValueError("Temperature must be above absolute zero")
    return -float(delta_g) * 4184 / (8.31446261815324 * kelvin * math.log(10))
