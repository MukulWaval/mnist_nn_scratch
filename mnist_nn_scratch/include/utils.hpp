#pragma once
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>

class Utils {
public:
    static void init_params(
        std::vector<std::vector<float>>& W1, std::vector<float>& b1,
        std::vector<std::vector<float>>& W2, std::vector<float>& b2
    ) {
        // Structure of the NN 
        // Input Layer => 784
        // Hidden layer 1 => 10
        // Hidden layer 2 => 10
        // Output layer => 10

        random_matrix(W1, 10, 784);
        random_vector(b1, 10);

        random_matrix(W2, 10, 10);
        random_vector(b2, 10);
    }

    static std::vector<float> relu(const std::vector<float>& Z) {
        // Initialize
        std::vector<float> A(Z.size());

        // For each element a, return ReLU(a)
        for (size_t i = 0; i < Z.size(); ++i)
            A[i] = std::max(0.0f, Z[i]);

        return A;
    }

    static std::vector<float> relu_deriv(const std::vector<float>& Z) {
        // Initialize
        std::vector<float> A(Z.size());

        // For each element a, return ReLU'(a)
        for (size_t i = 0; i < Z.size(); ++i)
            A[i] = Z[i] > 0 ? 1.0f : 0.0f;

        return A;
    }

    static std::vector<float> softmax(const std::vector<float>& Z) {
        // Initialize output vector
        std::vector<float> A(Z.size());

        // Find max(x)
        float max_val = *std::max_element(Z.begin(), Z.end());

        // Compute e^{z_i-max(z)}. (z_i-max(z) this is to keep values small.)
        float sum = 0.0f;
        for (float v : Z)
            sum += std::exp(v - max_val);

        // 0 <= A[i] <= 1
        for (size_t i = 0; i < Z.size(); ++i)
            A[i] = std::exp(Z[i] - max_val) / sum;

        return A;
    }

    static void forward_prop(
        const std::vector<std::vector<float>>& W1, const std::vector<float>& b1,
        const std::vector<std::vector<float>>& W2, const std::vector<float>& b2,
        const std::vector<float>& X,
        std::vector<float>& Z1, std::vector<float>& A1,
        std::vector<float>& Z2, std::vector<float>& A2
    ) {
        // Compute weighted sums and activations
        Z1 = mat_vec(W1, X, b1);
        A1 = relu(Z1);
        Z2 = mat_vec(W2, A1, b2);
        A2 = softmax(Z2);
    }

    static std::vector<float> one_hot(int label, int classes) {
        // Returns a list of zeros of length classes except the labelth index is 1
        std::vector<float> oh(classes, 0.0f);
        oh[label] = 1.0f;
        return oh;
    }

    static void backward_prop(
        const std::vector<float>& Z1, //pre-activation of hidden layer
        const std::vector<float>& A1, // activation after ReLU
        const std::vector<float>& A2, // softmax output (probabilities)
        const std::vector<std::vector<float>>& W2, // weights of second layer
        const std::vector<float>& X, // input image (784) 
        int Y, // true label (0–9)

        // outputs
        std::vector<std::vector<float>>& dW1, std::vector<float>& db1, // gradients for first layer
        std::vector<std::vector<float>>& dW2, std::vector<float>& db2 // gradients for second layer
    ) {
        // Encode. e.g. y = 3 turns into [ 0, 0, 0, 1, 0, 0, 0, 0, 0, 0 ]
        std::vector<float> Y_oh = one_hot(Y, 10);

        // Encourage big improvement for mistakes
        std::vector<float> dZ2(10);
        for (int i = 0; i < 10; ++i)
            dZ2[i] = A2[i] - Y_oh[i];

        // Map errors to each individual weight
        outer_product(dZ2, A1, dW2);

        // Assign bias gradient
        db2 = dZ2;

        std::vector<float> dA1 = matT_vec(W2, dZ2);
        std::vector<float> dZ1 = relu_deriv(Z1);
        for (int i = 0; i < 10; ++i)
            dZ1[i] *= dA1[i];

        // Map errors to each individual weight
        outer_product(dZ1, X, dW1);

        // Assign bias gradient
        db1 = dZ1;
    }

    static void update_params(
        std::vector<std::vector<float>>& W1, std::vector<float>& b1,
        std::vector<std::vector<float>>& W2, std::vector<float>& b2,
        const std::vector<std::vector<float>>& dW1, const std::vector<float>& db1,
        const std::vector<std::vector<float>>& dW2, const std::vector<float>& db2,
        float alpha
    ) {
        apply_grad(W1, dW1, alpha);
        apply_grad(b1, db1, alpha);

        apply_grad(W2, dW2, alpha);
        apply_grad(b2, db2, alpha);
    }

    static void save_matrix(const std::string& file, const std::vector<std::vector<float>>& M) {
        std::ofstream out(file, std::ios::binary);
        size_t rows = M.size();
        size_t cols = M[0].size();
        out.write((char*)&rows, sizeof(rows));
        out.write((char*)&cols, sizeof(cols));
        for (auto& r : M)
            out.write((char*)r.data(), cols * sizeof(float));
    }

    static void save_vector(const std::string& file, const std::vector<float>& v) {
        std::ofstream out(file, std::ios::binary);
        size_t size = v.size();
        out.write((char*)&size, sizeof(size));
        out.write((char*)v.data(), size * sizeof(float));
    }

    static void load_matrix(
        const std::string& file,
        std::vector<std::vector<float>>& M
    ) {
        std::ifstream in(file, std::ios::binary);
        if (!in.is_open()) {
            throw std::runtime_error("Failed to open " + file);
        }

        size_t rows, cols;
        in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        in.read(reinterpret_cast<char*>(&cols), sizeof(cols));

        M.assign(rows, std::vector<float>(cols));

        for (size_t i = 0; i < rows; ++i) {
            in.read(reinterpret_cast<char*>(M[i].data()),
                cols * sizeof(float));
        }
    }

    static void load_vector(
        const std::string& file,
        std::vector<float>& v
    ) {
        std::ifstream in(file, std::ios::binary);
        if (!in.is_open()) {
            throw std::runtime_error("Failed to open " + file);
        }

        size_t size;
        in.read(reinterpret_cast<char*>(&size), sizeof(size));

        v.resize(size);
        in.read(reinterpret_cast<char*>(v.data()),
            size * sizeof(float));
    }

private:
    static void random_matrix(std::vector<std::vector<float>>& M, int rows, int cols) {
        // Initialize with zeros
        M.assign(rows, std::vector<float>(cols));

        // Setup random number generator to generate numbers in [-0.5, 0.5]
        std::mt19937 gen(std::random_device{}());
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        // Loop over each row and col in M and assign random value
        for (auto& r : M)
            for (auto& v : r)
                v = dist(gen);
    }

    static void random_vector(std::vector<float>& v, int size) {
        // Initialize
        v.resize(size);

        // Setup random number generator to generate numbers in [-0.5, 0.5]
        std::mt19937 gen(std::random_device{}());
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        // Loop over each element in v and assign random value
        for (auto& x : v) x = dist(gen);
    }

    static std::vector<float> mat_vec(const std::vector<std::vector<float>>& M, const std::vector<float>& x, const std::vector<float>& b) {
        // Compute Z = M * x + b
        // where M is the weight matrix
        // x is the input matrix
        // b bias vector
        
        std::vector<float> Z(M.size());
        for (size_t i = 0; i < M.size(); ++i) {
            float sum = b[i];
            for (size_t j = 0; j < x.size(); ++j)
                sum += M[i][j] * x[j];
            Z[i] = sum;
        }
        return Z;
    }

    static std::vector<float> matT_vec(const std::vector<std::vector<float>>& M, const std::vector<float>& x) {
        std::vector<float> out(M[0].size(), 0.0f);
        for (size_t i = 0; i < M.size(); ++i)
            for (size_t j = 0; j < M[i].size(); ++j)
                out[j] += M[i][j] * x[i];
        return out;
    }

    static void outer_product(
        const std::vector<float>& a, const std::vector<float>& b, std::vector<std::vector<float>>& out
    ) {
        out.assign(a.size(), std::vector<float>(b.size()));
        for (size_t i = 0; i < a.size(); ++i)
            for (size_t j = 0; j < b.size(); ++j)
                out[i][j] = a[i] * b[j];
    }

    static void apply_grad(std::vector<std::vector<float>>& W, const std::vector<std::vector<float>>& dW, float lr) {
        for (size_t i = 0; i < W.size(); ++i)
            for (size_t j = 0; j < W[i].size(); ++j)
                W[i][j] -= lr * dW[i][j];
    }

    static void apply_grad(std::vector<float>& b, const std::vector<float>& db, float lr) {
        for (size_t i = 0; i < b.size(); ++i)
            b[i] -= lr * db[i];
    }
};
