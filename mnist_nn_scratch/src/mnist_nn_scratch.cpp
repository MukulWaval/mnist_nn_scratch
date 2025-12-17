#include <iostream>
#include <string>
#include "loader.hpp"
#include "utils.hpp"
#include "trainer.hpp"
#include "inference.hpp"

int main() {
    std::string dataset_path;
    std::cout << "Enter dataset folder path: ";
    std::getline(std::cin, dataset_path);

    restart:

    int choice;
    std::cout << "\nChoose mode:\n";
    std::cout << "1. Train model & save\n";
    std::cout << "2. Load model & get accuracy\n";
    std::cout << "3. Test single image\n";
    std::cout << "> ";
    std::cin >> choice;

    Loader loader(dataset_path);

    std::vector<std::vector<float>> X;
    std::vector<uint8_t> Y;

    if (choice == 1) {
        float lr;
        int iters;
        std::cout << "Learning rate: ";
        std::cin >> lr;
        std::cout << "Iterations: ";
        std::cin >> iters;

        if (!loader.load("train")) {
            std::cerr << "Failed to load training dataset\n";
            return 1;
        }

        X.reserve(loader.size());
        Y.reserve(loader.size());
        for (size_t i = 0; i < loader.size(); ++i) {
            X.push_back(loader.get_image(i));
            Y.push_back(loader.get_label(i));
        }

        std::vector<std::vector<float>> W1, W2;
        std::vector<float> b1, b2;

        Trainer::gradient_descent(X, Y, lr, iters, W1, b1, W2, b2);

        Utils::save_matrix(dataset_path + "/W1.bin", W1);
        Utils::save_vector(dataset_path + "/b1.bin", b1);
        Utils::save_matrix(dataset_path + "/W2.bin", W2);
        Utils::save_vector(dataset_path + "/b2.bin", b2);

        std::cout << "Model saved.\n";
    }

    else if (choice == 2) {
        if (!loader.load("test")) {
            std::cerr << "Failed to load dataset\n";
            return 1;
        }

        X.reserve(loader.size());
        Y.reserve(loader.size());
        for (size_t i = 0; i < loader.size(); ++i) {
            X.push_back(loader.get_image(i));
            Y.push_back(loader.get_label(i));
        }

        std::vector<std::vector<float>> W1, W2;
        std::vector<float> b1, b2;

        Utils::load_matrix(dataset_path + "/W1.bin", W1);
        Utils::load_vector(dataset_path + "/b1.bin", b1);
        Utils::load_matrix(dataset_path + "/W2.bin", W2);
        Utils::load_vector(dataset_path + "/b2.bin", b2);

        std::vector<int> preds;
        preds.reserve(X.size());

        for (auto& x : X)
            preds.push_back(Inference::make_prediction(x, W1, b1, W2, b2));

        float acc = Trainer::get_accuracy(preds, Y);
        std::cout << "Accuracy: " << acc << "\n";
    }

    else if (choice == 3) {
        if (!loader.load("test")) {
            std::cerr << "Failed to load dataset\n";
            return 1;
        }

        X.reserve(loader.size());
        Y.reserve(loader.size());
        for (size_t i = 0; i < loader.size(); ++i) {
            X.push_back(loader.get_image(i));
            Y.push_back(loader.get_label(i));
        }

        std::vector<std::vector<float>> W1, W2;
        std::vector<float> b1, b2;

        Utils::load_matrix(dataset_path + "/W1.bin", W1);
        Utils::load_vector(dataset_path + "/b1.bin", b1);
        Utils::load_matrix(dataset_path + "/W2.bin", W2);
        Utils::load_vector(dataset_path + "/b2.bin", b2);

        size_t idx;
        std::cout << "Enter image index: ";
        std::cin >> idx;

        Inference::test_prediction(
            X, Y, idx,
            W1, b1, W2, b2,
            dataset_path + "/" + std::to_string(idx) + ".pgm"
        );

        std::cout << "Image written to " << idx << ".pgm\n";
    }

    else {
        std::cout << "Invalid option.\n";
    }

    std::cout << "Would you like to exit [Y\\n]: ";
    char a;
    std::cin >> a;

    if (a == 'y' || a == 'Y') {
        goto restart;
    }

    return 0;
}
