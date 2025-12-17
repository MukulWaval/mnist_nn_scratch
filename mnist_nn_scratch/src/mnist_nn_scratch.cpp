#include "loader.hpp"
#include <iostream>
#include <fstream>
#include <vector>
#include <string>

static void save_pgm(
    const std::vector<float>& image,
    const std::string& filename,
    int width = 28,
    int height = 28
);

int main() {
    Loader loader("C:\\Users\\kedar\\source\\repos\\mnist_nn_scratch\\datasets");

    if (!loader.load("train")) {
        return 1;
    }

    save_pgm(
        loader.get_image(0),
        "C:\\Users\\kedar\\Downloads\\sample.pgm"
    );

    std::cin.get();
    return 0;
}

static void save_pgm(
    const std::vector<float>& image,
    const std::string& filename,
    int width,
    int height
) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
        std::cerr << "Failed to write PGM file\n";
        return;
    }

    out << "P5\n" << width << " " << height << "\n255\n";

    for (float v : image) {
        unsigned char pixel =
            static_cast<unsigned char>(v * 255.0f);
        out.write(reinterpret_cast<char*>(&pixel), 1);
    }
}
