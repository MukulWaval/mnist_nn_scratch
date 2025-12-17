#pragma once
#include "utils.hpp"
#include <iostream>
#include <vector>

class Trainer {
public:
    static int get_prediction(const std::vector<float>& A2) {
        int idx = 0;
        float max_val = A2[0];

        for (int i = 1; i < (int)A2.size(); ++i) {
            if (A2[i] > max_val) {
                max_val = A2[i];
                idx = i;
            }
        }
        return idx;
    }

    static float get_accuracy(
        const std::vector<int>& predictions,
        const std::vector<uint8_t>& labels
    ) {
        int correct = 0;
        for (size_t i = 0; i < labels.size(); ++i) {
            if (predictions[i] == labels[i])
                correct++;
        }
        return static_cast<float>(correct) / labels.size();
    }

    static void gradient_descent(
        const std::vector<std::vector<float>>& X,
        const std::vector<uint8_t>& Y,
        float alpha,
        int iterations,
        std::vector<std::vector<float>>& W1, std::vector<float>& b1,
        std::vector<std::vector<float>>& W2, std::vector<float>& b2
    ) {
        Utils::init_params(W1, b1, W2, b2);

        std::vector<float> Z1, A1, Z2, A2;
        std::vector<std::vector<float>> dW1, dW2;
        std::vector<float> db1, db2;

        for (int iter = 0; iter < iterations; ++iter) {
            std::vector<int> predictions;
            predictions.reserve(X.size());

            for (size_t i = 0; i < X.size(); ++i) {
                Utils::forward_prop(
                    W1, b1, W2, b2,
                    X[i],
                    Z1, A1, Z2, A2
                );

                predictions.push_back(get_prediction(A2));

                Utils::backward_prop(
                    Z1, A1, A2,
                    W2,
                    X[i], Y[i],
                    dW1, db1,
                    dW2, db2
                );

                Utils::update_params(
                    W1, b1, W2, b2,
                    dW1, db1,
                    dW2, db2,
                    alpha
                );
            }
            float acc = get_accuracy(predictions, Y);
            std::cout << "Iteration " << iter << " | Accuracy: " << acc << "\n";
        }
    }
};
