#include <iostream>
#include <vector>
#include <random>

using namespace std;

class Convolutional {
public:
    int depth, input_depth, input_height, input_width;
    int kernel_size;
    // Kernels: shape [depth][input_depth][kernel_size][kernel_size]
    vector<vector<vector<vector<double>>>> kernels;
    // Biases: shape [depth][output_height][output_width]
    vector<vector<vector<double>>> biases;
    
    // Saved input from the forward pass for backpropagation
    vector<vector<vector<double>>> last_input;

    Convolutional(vector<int> input_shape, int kernel_size, int depth)
        : depth(depth), kernel_size(kernel_size) {
        input_depth = input_shape[0];
        input_height = input_shape[1];
        input_width = input_shape[2];
        
        int output_height = input_height - kernel_size + 1;
        int output_width = input_width - kernel_size + 1;
        
        kernels.resize(depth, vector<vector<vector<double>>>(input_depth, vector<vector<double>>(kernel_size, vector<double>(kernel_size))));
        biases.resize(depth, vector<vector<double>>(output_height, vector<double>(output_width)));
        
        random_device rd;
        mt19937 gen(rd());
        normal_distribution<double> d(0, 1);
        
        for (int i = 0; i < depth; ++i) {
            for (int j = 0; j < input_depth; ++j) {
                for (int k = 0; k < kernel_size; ++k) {
                    for (int l = 0; l < kernel_size; ++l) {
                        kernels[i][j][k][l] = d(gen);
                    }
                }
            }
            for (int k = 0; k < output_height; ++k) {
                for (int l = 0; l < output_width; ++l) {
                    biases[i][k][l] = d(gen);
                }
            }
        }
    }

    // Forward pass: computes convolution (via correlation) of the input with kernels and adds biases.
    vector<vector<vector<double>>> forward(const vector<vector<vector<double>>>& input) {
        last_input = input;
        int output_height = input_height - kernel_size + 1;
        int output_width = input_width - kernel_size + 1;
        // Start with biases
        vector<vector<vector<double>>> output = biases;
        
        for (int i = 0; i < depth; ++i) {
            for (int j = 0; j < input_depth; ++j) {
                for (int k = 0; k < output_height; ++k) {
                    for (int l = 0; l < output_width; ++l) {
                        for (int m = 0; m < kernel_size; ++m) {
                            for (int n = 0; n < kernel_size; ++n) {
                                output[i][k][l] += input[j][k + m][l + n] * kernels[i][j][m][n];
                            }
                        }
                    }
                }
            }
        }
        return output;
    }

    // Backward pass: computes gradients, updates kernels and biases, and returns the gradient with respect to the input.
    vector<vector<vector<double>>> backward(const vector<vector<vector<double>>>& output_gradient, double learning_rate) {
        int output_height = input_height - kernel_size + 1;
        int output_width = input_width - kernel_size + 1;
        
        // Compute kernel gradients via valid correlation between input and output_gradient.
        vector<vector<vector<vector<double>>>> kernels_gradient(
            depth, vector<vector<vector<double>>>(input_depth, vector<vector<double>>(kernel_size, vector<double>(kernel_size, 0.0))));
        
        for (int i = 0; i < depth; i++) {
            for (int j = 0; j < input_depth; j++) {
                for (int m = 0; m < kernel_size; m++) {
                    for (int n = 0; n < kernel_size; n++) {
                        double sum = 0.0;
                        for (int r = 0; r < output_height; r++) {
                            for (int c = 0; c < output_width; c++) {
                                sum += last_input[j][r + m][c + n] * output_gradient[i][r][c];
                            }
                        }
                        kernels_gradient[i][j][m][n] = sum;
                    }
                }
            }
        }
        
        // Compute input gradient via full convolution (using flipped kernels).
        vector<vector<vector<double>>> input_gradient(
            input_depth, vector<vector<double>>(input_height, vector<double>(input_width, 0.0)));
        
        for (int i = 0; i < depth; i++) {
            for (int j = 0; j < input_depth; j++) {
                for (int r = 0; r < output_height; r++) {
                    for (int c = 0; c < output_width; c++) {
                        for (int m = 0; m < kernel_size; m++) {
                            for (int n = 0; n < kernel_size; n++) {
                                input_gradient[j][r + m][c + n] += output_gradient[i][r][c] *
                                    kernels[i][j][kernel_size - 1 - m][kernel_size - 1 - n];
                            }
                        }
                    }
                }
            }
        }
        
        // Update kernels and biases.
        for (int i = 0; i < depth; i++) {
            for (int j = 0; j < input_depth; j++) {
                for (int m = 0; m < kernel_size; m++) {
                    for (int n = 0; n < kernel_size; n++) {
                        kernels[i][j][m][n] -= learning_rate * kernels_gradient[i][j][m][n];
                    }
                }
            }
            for (int r = 0; r < output_height; r++) {
                for (int c = 0; c < output_width; c++) {
                    biases[i][r][c] -= learning_rate * output_gradient[i][r][c];
                }
            }
        }
        
        return input_gradient;
    }
};
