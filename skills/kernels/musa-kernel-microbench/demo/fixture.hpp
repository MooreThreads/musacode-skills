#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

inline int integer_arg(const char* text, int min, int max) {
    char* end = nullptr;
    const long number = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || number < min || number > max) {
        throw std::invalid_argument("integer argument out of range");
    }
    return static_cast<int>(number);
}

inline float fixture(int i) {
    return static_cast<float>(i % 257 - 128) / 256.0f;
}

struct Comparison {
    double max_abs_diff = 0.0;
    int nonfinite = 0;

    void add(float actual, float expected) {
        if (!std::isfinite(actual) || !std::isfinite(expected)) {
            ++nonfinite;
            return;
        }
        max_abs_diff = std::max(max_abs_diff, std::abs(double(actual) - expected));
    }

    bool passes(double tolerance = 0.0) const {
        return nonfinite == 0 && max_abs_diff <= tolerance;
    }
};

inline double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values.at(values.size() / 2);
}
