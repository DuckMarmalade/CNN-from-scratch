#include "activation.hpp"
#include <cmath>

// Helper function for element-wise tanh
vector<vector<double>> tanh_activation(const vector<vector<double>>& x) {
    vector<vector<double>> result = x;
    for (size_t i = 0; i < x.size(); i++) {
        for (size_t j = 0; j < x[i].size(); j++) {
            result[i][j] = tanh(x[i][j]);
        }
    }
    return result;
}

// Helper function for element-wise tanh derivative
vector<vector<double>> tanh_prime_activation(const vector<vector<double>>& x) {
    vector<vector<double>> result = x;
    for (size_t i = 0; i < x.size(); i++) {
        for (size_t j = 0; j < x[i].size(); j++) {
            double tanh_x = tanh(x[i][j]);
            result[i][j] = 1 - tanh_x * tanh_x;
        }
    }
    return result;
}

// Helper function for element-wise sigmoid
vector<vector<double>> sigmoid_activation(const vector<vector<double>>& x) {
    vector<vector<double>> result = x;
    for (size_t i = 0; i < x.size(); i++) {
        for (size_t j = 0; j < x[i].size(); j++) {
            result[i][j] = 1.0 / (1.0 + exp(-x[i][j]));
        }
    }
    return result;
}

// Helper function for element-wise sigmoid derivative
vector<vector<double>> sigmoid_prime_activation(const vector<vector<double>>& x) {
    vector<vector<double>> result = x;
    for (size_t i = 0; i < x.size(); i++) {
        for (size_t j = 0; j < x[i].size(); j++) {
            double s = 1.0 / (1.0 + exp(-x[i][j]));
            result[i][j] = s * (1 - s);
        }
    }
    return result;
}

// Tanh activation class
class Tanh : public Activation {
public:
    Tanh() : Activation(tanh_activation, tanh_prime_activation) {}
};

// Sigmoid activation class
class Sigmoid : public Activation {
public:
    Sigmoid() : Activation(sigmoid_activation, sigmoid_prime_activation) {}
};

// Softmax activation class
class Softmax : public Activation {
public:
    Softmax() : Activation(
        [](const vector<vector<double>>& x) {
            vector<vector<double>> result = x;
            for (size_t i = 0; i < x.size(); i++) {
                // Find max for numerical stability
                double max_val = x[i][0];
                for (size_t j = 1; j < x[i].size(); j++) {
                    max_val = max(max_val, x[i][j]);
                }
                
                // Compute exp and sum
                double sum = 0.0;
                for (size_t j = 0; j < x[i].size(); j++) {
                    result[i][j] = exp(x[i][j] - max_val);
                    sum += result[i][j];
                }
                
                // Normalize
                for (size_t j = 0; j < x[i].size(); j++) {
                    result[i][j] /= sum;
                }
            }
            return result;
        },
        [](const vector<vector<double>>& x) { return x; } // Dummy function, backward is overridden
    ) {}

    vector<vector<double>> backward(const vector<vector<double>>& output_gradient, double learning_rate) override {
        vector<vector<double>> result = output_gradient;
        for (size_t i = 0; i < output_gradient.size(); i++) {
            size_t n = output_gradient[i].size();
            for (size_t j = 0; j < n; j++) {
                double sum = 0.0;
                for (size_t k = 0; k < n; k++) {
                    if (j == k) {
                        sum += output_gradient[i][k] * last_input[i][k] * (1 - last_input[i][k]);
                    } else {
                        sum += output_gradient[i][k] * last_input[i][k] * (-last_input[i][j]);
                    }
                }
                result[i][j] = sum;
            }
        }
        return result;
    }
}; 