#include <vector>
#include <cmath>

using namespace std;

double mse(const vector<vector<double>>& y_true, const vector<vector<double>>& y_pred) {
    double sum = 0.0;
    int size = 0;
    
    for (size_t i = 0; i < y_true.size(); i++) {
        for (size_t j = 0; j < y_true[i].size(); j++) {
            double diff = y_true[i][j] - y_pred[i][j];
            sum += diff * diff;
            size++;
        }
    }
    
    return sum / size;
}

vector<vector<double>> mse_prime(const vector<vector<double>>& y_true, const vector<vector<double>>& y_pred) {
    vector<vector<double>> gradient = y_pred;
    int size = 0;
    
    for (size_t i = 0; i < y_true.size(); i++) {
        for (size_t j = 0; j < y_true[i].size(); j++) {
            gradient[i][j] = 2 * (y_pred[i][j] - y_true[i][j]);
            size++;
        }
    }
    
    for (size_t i = 0; i < gradient.size(); i++) {
        for (size_t j = 0; j < gradient[i].size(); j++) {
            gradient[i][j] /= size;
        }
    }
    
    return gradient;
}

double binary_cross_entropy(const vector<vector<double>>& y_true, const vector<vector<double>>& y_pred) {
    double sum = 0.0;
    int size = 0;
    
    for (size_t i = 0; i < y_true.size(); i++) {
        for (size_t j = 0; j < y_true[i].size(); j++) {
            double epsilon = 1e-15;
            double pred = max(min(y_pred[i][j], 1.0 - epsilon), epsilon);
            
            sum += -y_true[i][j] * log(pred) - (1 - y_true[i][j]) * log(1 - pred);
            size++;
        }
    }
    
    return sum / size;
}

vector<vector<double>> binary_cross_entropy_prime(const vector<vector<double>>& y_true, const vector<vector<double>>& y_pred) {
    vector<vector<double>> gradient = y_pred;
    int size = 0;
    
    for (size_t i = 0; i < y_true.size(); i++) {
        for (size_t j = 0; j < y_true[i].size(); j++) {
            double epsilon = 1e-15;
            double pred = max(min(y_pred[i][j], 1.0 - epsilon), epsilon);
            
            gradient[i][j] = ((1 - y_true[i][j]) / (1 - pred) - y_true[i][j] / pred);
            size++;
        }
    }
    
    for (size_t i = 0; i < gradient.size(); i++) {
        for (size_t j = 0; j < gradient[i].size(); j++) {
            gradient[i][j] /= size;
        }
    }
    
    return gradient;
} 

double categorical_cross_entropy(const vector<int>& y_true, const vector<vector<double>>& y_pred) {
    double sum = 0.0;
    int size = y_true.size();
    
    for (size_t i = 0; i < y_true.size(); i++) {
        double epsilon = 1e-15;
        double pred = max(min(y_pred[i][y_true[i]], 1.0 - epsilon), epsilon);
        sum += -log(pred);
    }
    
    return sum / size;
}

vector<vector<double>> categorical_cross_entropy_prime(const vector<int>& y_true, const vector<vector<double>>& y_pred) {
    vector<vector<double>> gradient = y_pred;
    int size = y_true.size();
    
    for (size_t i = 0; i < y_true.size(); i++) {
        for (size_t j = 0; j < y_pred[i].size(); j++) {
            double epsilon = 1e-15;
            double pred = max(min(y_pred[i][j], 1.0 - epsilon), epsilon);
            
            if (j == y_true[i]) {
                gradient[i][j] = -1.0 / pred;
            } else {
                gradient[i][j] = 0.0;
            }
        }
    }
    
    for (size_t i = 0; i < gradient.size(); i++) {
        for (size_t j = 0; j < gradient[i].size(); j++) {
            gradient[i][j] /= size;
        }
    }
    
    return gradient;
}

