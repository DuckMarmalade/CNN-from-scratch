#include <vector>
#include <random>

using namespace std;

class Dense {
public:
    int input_size, output_size;
    // Weights: shape (output_size x input_size)
    vector<vector<double>> weights;
    // Biases: shape (output_size x 1)
    vector<vector<double>> bias;
    // Saved input from forward pass for backpropagation
    vector<vector<double>> last_input;

    Dense(int input_size, int output_size) : input_size(input_size), output_size(output_size) {
        weights.resize(output_size, vector<double>(input_size));
        bias.resize(output_size, vector<double>(1));
        
        random_device rd;
        mt19937 gen(rd());
        normal_distribution<double> d(0, 1);
        
        for (int i = 0; i < output_size; i++) {
            for (int j = 0; j < input_size; j++) {
                weights[i][j] = d(gen);
            }
            bias[i][0] = d(gen);
        }
    }

    // Forward pass: output = weights * input + bias
    // Expects input as a column vector (input_size x 1)
    vector<vector<double>> forward(const vector<vector<double>>& input) {
        last_input = input;
        vector<vector<double>> output(output_size, vector<double>(1, 0.0));
        for (int i = 0; i < output_size; i++) {
            double sum = 0.0;
            for (int j = 0; j < input_size; j++) {
                sum += weights[i][j] * input[j][0];
            }
            output[i][0] = sum + bias[i][0];
        }
        return output;
    }

    // Backward pass:
    //  - output_gradient: gradient of loss with respect to the layer output (output_size x 1)
    //  - learning_rate: step size for updates
    // Returns the gradient with respect to the input (input_size x 1)
    vector<vector<double>> backward(const vector<vector<double>>& output_gradient, double learning_rate) {
        // Compute weights gradient: (output_size x 1) * (1 x input_size)
        vector<vector<double>> weights_gradient(output_size, vector<double>(input_size, 0.0));
        for (int i = 0; i < output_size; i++) {
            for (int j = 0; j < input_size; j++) {
                weights_gradient[i][j] = output_gradient[i][0] * last_input[j][0];
            }
        }

        // Compute input gradient: weights^T * output_gradient (input_size x 1)
        vector<vector<double>> input_gradient(input_size, vector<double>(1, 0.0));
        for (int j = 0; j < input_size; j++) {
            double sum = 0.0;
            for (int i = 0; i < output_size; i++) {
                sum += weights[i][j] * output_gradient[i][0];
            }
            input_gradient[j][0] = sum;
        }

        // Update weights and biases via gradient descent.
        for (int i = 0; i < output_size; i++) {
            for (int j = 0; j < input_size; j++) {
                weights[i][j] -= learning_rate * weights_gradient[i][j];
            }
            bias[i][0] -= learning_rate * output_gradient[i][0];
        }

        return input_gradient;
    }
};
