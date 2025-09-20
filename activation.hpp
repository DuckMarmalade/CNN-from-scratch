#ifndef ACTIVATION_HPP
#define ACTIVATION_HPP

#include <vector>
#include <functional>

using namespace std;

class Activation {
public:
    using ActivationFunction = function<vector<vector<double>>(const vector<vector<double>>&)>;
    
    Activation(ActivationFunction activation, ActivationFunction activation_prime)
        : activation(activation), activation_prime(activation_prime) {}

    virtual vector<vector<double>> forward(const vector<vector<double>>& input) {
        last_input = input;
        return activation(input);
    }

    virtual vector<vector<double>> backward(const vector<vector<double>>& output_gradient, double learning_rate) {
        vector<vector<double>> result = output_gradient;
        for (size_t i = 0; i < output_gradient.size(); i++) {
            for (size_t j = 0; j < output_gradient[i].size(); j++) {
                result[i][j] *= activation_prime(last_input)[i][j];
            }
        }
        return result;
    }

protected:
    ActivationFunction activation;
    ActivationFunction activation_prime;
    vector<vector<double>> last_input;
}; 
#endif 