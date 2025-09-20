#ifndef LOSS_HPP
#define LOSS_HPP

#include <vector>

// Mean Squared Error loss function
double mse(const std::vector<std::vector<double>>& y_true, const std::vector<std::vector<double>>& y_pred);

// Mean Squared Error derivative
std::vector<std::vector<double>> mse_prime(const std::vector<std::vector<double>>& y_true, const std::vector<std::vector<double>>& y_pred);

// Binary Cross Entropy loss function
double binary_cross_entropy(const std::vector<std::vector<double>>& y_true, const std::vector<std::vector<double>>& y_pred);

// Binary Cross Entropy derivative
std::vector<std::vector<double>> binary_cross_entropy_prime(const std::vector<std::vector<double>>& y_true, const std::vector<std::vector<double>>& y_pred);

// Categorical Cross Entropy loss function
double categorical_cross_entropy(const std::vector<std::vector<double>>& y_true, const std::vector<std::vector<double>>& y_pred);

// Categorical Cross Entropy derivative
std::vector<std::vector<double>> categorical_cross_entropy_prime(const std::vector<std::vector<double>>& y_true, const std::vector<std::vector<double>>& y_pred);

#endif // LOSS_HPP
