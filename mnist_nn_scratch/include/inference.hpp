#pragma once
#include "utils.hpp"
#include <iostream>
#include <fstream>

class Inference {
public:
    static int make_prediction(
        const std::vector<float>& X,
        const std::vector<std::vector<float>>& W1, const std::vector<float>& b1,
        const std::vector<std::vector<float>>& W2, const std::vector<float>& b2
    ) {
        std::vector<float> Z1, A1, Z2, A2;
        Utils::forward_prop(
            W1, b1, W2, b2,
            X,
            Z1, A1, Z2, A2
        );

        return argmax(A2);
    }

    static void test_prediction(
        const std::vector<std::vector<float>>& X,
        const std::vector<uint8_t>& Y,
        size_t index,
        const std::vector<std::vector<float>>& W1, const std::vector<float>& b1,
        const std::vector<std::vector<float>>& W2, const std::vector<float>& b2,
        const std::string& out_file = "sample.pgm"
    ) {
        const std::vector<float>& image = X[index];
        int prediction = make_prediction(image, W1, b1, W2, b2);

        std::cout << "Prediction: " << prediction << "\n";
        std::cout << "Label:      " << (int)Y[index] << "\n";

        save_pgm(image, out_file);
        std::cout << "Saved image to " << out_file << "\n";
    }

private:
    static int argmax(const std::vector<float>& v) {
        int idx = 0;
        float max_val = v[0];
        for (int i = 1; i < (int)v.size(); ++i) {
            if (v[i] > max_val) {
                max_val = v[i];
                idx = i;
            }
        }
        return idx;
    }

    static void save_pgm(
        const std::vector<float>& image,
        const std::string& filename,
        int width = 28,
        int height = 28
    ) {
        std::ofstream out(filename, std::ios::binary);
        out << "P5\n" << width << " " << height << "\n255\n";

        for (float v : image) {
            unsigned char pixel =
                static_cast<unsigned char>(v * 255.0f);
            out.write(reinterpret_cast<char*>(&pixel), 1);
        }
    }
};
