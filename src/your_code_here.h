#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <span>
#include <tuple>
#include <vector>

#include "helpers.h"

/*
 * Utility functions.
 */

template<typename T>
int getImageOffset(const Image<T>& image, int x, int y)
{
    // Return offset of the pixel at column x and row y in memory such that 
    // the pixel can be accessed by image.data[offset].
    // 
    // Note, that the image is stored in row-first order, 
    // ie. is the order of [x,y] pixels is [0,0],[1,0],[2,0]...[0,1],[1,1][2,1],...
    //
    // Image size can be accessed using image.width and image.height.

    return x + (y * image.width);
}


#pragma region HDR TMO

glm::vec2 getRGBImageMinMax(const ImageRGB& image) {

    auto min_val = 0.0f;
    auto max_val = 0.0f;

    // Write a code that will return minimum value (min of all color channels and pixels) and maximum value as a glm::vec2(min,max).
    
    // Note: Parallelize the code using OpenMP directives.

    #pragma omp parallel for reduction(min : min_val) reduction(max : max_val)
    for (int i = 0; i < image.data.size(); i++) {
        auto pixel = image.data[i];
        auto local_min = std::min(std::min(pixel.r, pixel.g), pixel.b);
        auto local_max = std::max(std::max(pixel.r, pixel.g), pixel.b);

        min_val = std::min(min_val, local_min);
        max_val = std::max(max_val, local_max);
    }

    // Return min and max value as x and y components of a vector.
    return glm::vec2(min_val, max_val);
}


ImageRGB normalizeRGBImage(const ImageRGB& image)
{
    // Create an empty image of the same size as input.
    auto result = ImageRGB(image.width, image.height);

    // Find min and max values.
    glm::vec2 min_max = getRGBImageMinMax(image);

    float range = min_max.y - min_max.x;
    float min = min_max.x;

    // Fill the result with normalized image values (ie, fit the image to [0,1] range).    
    
    #pragma omp parallel for
    for (int i = 0; i < image.data.size(); i++) {
        // pixel.rgb = (pixel.rgb - min) / (max - min)

        result.data[i] = (image.data[i] - min) / range;
    }

    return result;
}

ImageRGB applyGamma(const ImageRGB& image, const float gamma)
{
    // Create an empty image of the same size as input.
    auto result = ImageRGB(image.width, image.height);

    // Fill the result with gamma mapped pixel values (result = image^gamma).    
    
    #pragma omp parallel for
    for (int i = 0; i < image.data.size(); i++) {
        result.data[i] = glm::pow(image.data[i], glm::vec3(gamma));
    }

    return result;
}

/*
    Main algorithm.
*/

/// <summary>
/// Compute luminance from a linear RGB image.
/// </summary>
/// <param name="rgb">A linear RGB image</param>
/// <returns>log-luminance</returns>
ImageFloat rgbToLuminance(const ImageRGB& rgb)
{
    // RGB to luminance weights defined in ITU R-REC-BT.601 in the R,G,B order.
    const auto WEIGHTS_RGB_TO_LUM = glm::vec3(0.299f, 0.587f, 0.114f);
    // An empty luminance image.
    auto luminance = ImageFloat(rgb.width, rgb.height);
    // Fill the image by logarithmic luminace.
    // Luminance is a linear combination of the red, green and blue channels using the weights above.

    #pragma omp parallel for
    for (int i = 0; i < rgb.data.size(); i++) {
        luminance.data[i] = glm::dot(rgb.data[i], WEIGHTS_RGB_TO_LUM);
    }

    return luminance;
}

float gauss1D(const float mu, const float std, const float x) {
    float norm = 1.0 / (std::sqrt(2 * 3.1415) * std);
    float exp_term = std::exp(-0.5 * std::pow((x - mu) / std, 2));

    return norm * exp_term;
}

float gauss2D(const glm::vec2 mu, const float std, const glm::vec2 x) {
    auto x_comp = gauss1D(mu.x, std, x.x);
    auto y_comp = gauss1D(mu.y, std, x.y);

    return x_comp * y_comp;
}

/// <summary>
/// Applies the bilateral filter on the given intensity image.
/// Crop kernel for areas close to boundary, i.e., pixels that fall outside of the input image are skipped
/// and do not influence the image. 
/// If you see a darkening near borders, you likely do this wrong.
/// </summary>
/// <param name="H">The intensity image to be filtered.</param>
/// <param name="size">The kernel size, which is always odd (size == 2 * radius + 1).</param>
/// <param name="space_sigma">spatial sigma value of a gaussian kernel.</param>
/// <param name="range_sigma">intensity sigma value of a gaussian kernel.</param>
/// <returns>ImageFloat, the filtered intensity.</returns>
ImageFloat bilateralFilter(const ImageFloat& H, const int size, const float space_sigma, const float range_sigma)
{
    // The filter size is always odd.
    assert(size % 2 == 1);

    // Empty output image.
    auto result = ImageFloat(H.width, H.height);

    #pragma omp parallel for
    for (int i = 0; i < H.data.size(); i++) {
        int half_size = (size - 1) / 2;

        auto p = H.data[i];

        float res = 0.0f;
        float k_norm = 0.0f;

        int x = i % H.width;
        int y = i / H.width;

        glm::vec2 p_loc(x, y);

        #pragma omp parallel for reduction(+:res, k_norm)
        for (int j = -half_size; j <= half_size; j++) {
            for (int k = -half_size; k <= half_size; k++) {
                auto n_x = x + j;
                auto n_y = y + k;

                if (n_x < 0 || n_x >= H.width || n_y < 0 || n_y >= H.height)
                    continue;

                auto jk = n_x + (n_y * H.width);

                auto p_jk = H.data[jk];

                auto fac = gauss2D(p_loc, space_sigma, glm::vec2(n_x, n_y)) * gauss1D(p, range_sigma, p_jk);

                k_norm += fac;

                res += p_jk * fac;
            }
        }

        result.data[i] = res / k_norm;

    }

    // Return filtered intensity.
    return result;
}


/// <summary>
/// Reduces contrast of an intensity image decomposed in log space (nautral log => ln) and converts it back to the linear space.
/// Follow instructions from the slides for a correct operation order.
/// </summary>
/// <param name="base_layer">base layer in ln space</param>
/// <param name="detail_layer">detail layer in ln space</param>
/// <param name="base_scale">scaling factor for the base layer</param>
/// <param name="output_gain">scaling factor for the linear output</param>
/// <returns></returns>
ImageFloat applyDurandToneMappingOperator(const ImageFloat& base_layer, const ImageFloat& detail_layer, const float base_scale, const float output_gain)
{
    // Empty output image.
    auto result = ImageFloat(base_layer.width, base_layer.height);

    #pragma omp parallel for
    for (int i = 0; i < base_layer.data.size(); i++) {
        result.data[i] = std::exp((base_layer.data[i] * base_scale) + detail_layer.data[i]) * output_gain;
    }

    // Return final result as SDR.
    return result;
}

/// <summary>
/// Rescale RGB by luminances ratio and clamp the output to range [0,1].
/// All values are in "linear space" (ie., not in log space).
/// </summary>
/// <param name="original_rgb">Original RGB image</param>
/// <param name="original_luminance">original luminance</param>
/// <param name="new_luminance">new (target) luminance</param>
/// <param name="saturation">saturation correction coefficient</param>
/// <returns>new RGB image</returns>
ImageRGB rescaleRgbByLuminance(const ImageRGB& original_rgb, const ImageFloat& original_luminance, const ImageFloat& new_luminance, const float saturation = 0.5f)
{
    // EPSILON for thresholding the divisior.
    const float EPSILON = 1e-7f;
    // An empty RGB image for the result.
    auto result = ImageRGB(original_rgb.width, original_rgb.height);

    for (int i = 0; i < original_rgb.data.size(); i++) {
        auto owl = original_rgb.data[i] / std::max(original_luminance.data[i], EPSILON);
        auto powered = glm::vec3(std::pow(owl.r, saturation), std::pow(owl.g, saturation), std::pow(owl.b, saturation));
        auto nli = powered* new_luminance.data[i];
        result.data[i] = glm::clamp(nli, glm::vec3(0), glm::vec3(1));
    }

    return result;
}



#pragma endregion HDR TMO


#pragma region Poisson editing


/// <summary>
/// Compute dX and dY gradients of an image. 
/// The output is expected to be 1px bigger than the input to contain all "over-the-boundary" gradients.
/// The input image is considered to be padded by zeros.
/// </summary>
/// <param name="image">input scalar image</param>
/// <returns>grad image</returns>
ImageGradient getGradients(const ImageFloat& image)
{
    // An empty gradient pair (dx, dy).
    auto grad = ImageGradient({ image.width + 1, image.height + 1 }, { image.width + 1, image.height + 1 });

    auto w = grad.dx.width;
    auto h = grad.dx.height;

    #pragma omp parallel for collapse(2)
    for (int x = 0; x < w; x++) {
        for (int y = 0; y < h; y++) {

            int image_x = std::min(x, image.width - 1);
            int image_y = std::min(y, image.height - 1);

            // Handle "edge" cases hihi
            if (x == 0) {
                grad.dx.data[getImageOffset(grad.dx, x, y)] = image.data[getImageOffset(image, image_x, image_y)];
            } else if (x == image.width) {
                grad.dx.data[getImageOffset(grad.dx, x, y)] = -image.data[getImageOffset(image, image_x, image_y)];
            } else {
                grad.dx.data[getImageOffset(grad.dx, x, y)] = image.data[getImageOffset(image, image_x, image_y)] - image.data[getImageOffset(image, image_x - 1, image_y)];
            }

            if (y == 0) {
                grad.dy.data[getImageOffset(grad.dy, x, y)] = image.data[getImageOffset(image, image_x, image_y)];
            } else if (y == image.height) {
                grad.dy.data[getImageOffset(grad.dy, x, y)] = -image.data[getImageOffset(image, image_x, image_y)];
            } else {
                grad.dy.data[getImageOffset(grad.dy, x, y)] = image.data[getImageOffset(image, image_x, image_y)] - image.data[getImageOffset(image, image_x, image_y - 1)];
            }

        }
    }

    // Return both gradients in an ImageGradient struct.
    return grad;
}

/// <summary>
/// Merges two gradient images:
/// - Use source gradients where source_mask > 0.5
/// - Use target gradients where source_mask <= 0.5
/// - Set gradients to 0 for gradients crossing the mask boundary (see slides).
/// Warning: dX and dY gradients often do not cross the boundary at the same time.
/// Refer to the slides for details.
/// </summary>
/// <param name="source"></param>
/// <param name="target"></param>
/// <param name="source_mask"></param>
/// <returns></returns>
ImageGradient copySourceGradientsToTarget(const ImageGradient& source, const ImageGradient& target, const ImageFloat& source_mask)
{   
    // An empty gradient pair (dx, dy).
    ImageGradient result = ImageGradient({ target.dx.width, target.dx.height }, { target.dx.width, target.dx.height });

    auto w = result.dx.width;
    auto h = result.dx.height;

    #pragma omp parallel for collapse(2)
    for (int x = 1; x < w; x++) {
        for (int y = 1; y < h; y++) {

            auto mask_val = source_mask.data[getImageOffset(source_mask, x - 1, y - 1)];
            auto next_x_val = source_mask.data[getImageOffset(source_mask, std::min(x, w - 2), y - 1)];
            auto next_y_val = source_mask.data[getImageOffset(source_mask, x - 1, std::min(y, h - 2))];

            bool skip_x = false;
            bool skip_y = false;

            if ((mask_val > 0.5 && next_x_val <= 0.5) || (mask_val <= 0.5 && next_x_val > 0.5)) {
                skip_x = true;
            }

            if ((mask_val > 0.5 && next_y_val <= 0.5) || (mask_val <= 0.5 && next_y_val > 0.5)) {
                skip_y = true;
            }

            if (mask_val > 0.5) {
                result.dx.data[getImageOffset(result.dx, x, y)] = skip_x ? 0.0f : source.dx.data[getImageOffset(source.dx, x, y)];
                result.dy.data[getImageOffset(result.dy, x, y)] = skip_y ? 0.0f : source.dy.data[getImageOffset(source.dy, x, y)];
            } else {
                result.dx.data[getImageOffset(result.dx, x, y)] = skip_x ? 0.0f : target.dx.data[getImageOffset(target.dx, x, y)];
                result.dy.data[getImageOffset(result.dy, x, y)] = skip_y ? 0.0f : target.dy.data[getImageOffset(target.dy, x, y)];
            }
        }
    }

    return result;
}



/// <summary>
/// Computes divergence from gradients.
/// The output is expected to be 1px bigger than the gradients to contain all "over-the-boundary" derivatives.
/// The input gradient image is considered to be padded by zeros.
/// Refer to the slides for details.
/// </summary>
/// <param name="gradients">gradients</param>
/// <returns>div G</returns>
ImageFloat getDivergence(ImageGradient& gradients)
{

    // An empty divergence field.
    auto div_G = ImageFloat(gradients.dx.width + 1, gradients.dx.height + 1);

    auto w = div_G.width;
    auto h = div_G.height;

    #pragma omp parallel for collapse(2)
        for (int x = 0; x < w; x++) {
            for (int y = 0; y < h; y++) {

                int grad_x = std::min(x, gradients.dx.width - 1);
                int grad_y = std::min(y, gradients.dy.height - 1);

                float x_component = 0.0f;
                float y_component = 0.0f;

                // Handle "edge" cases hihi
                if (x == 0) {
                    x_component = gradients.dx.data[getImageOffset(gradients.dx, grad_x, grad_y)];
                } else if (x == gradients.dx.width) {
                    x_component = -gradients.dx.data[getImageOffset(gradients.dx, grad_x, grad_y)];
                } else {
                    x_component = gradients.dx.data[getImageOffset(gradients.dx, grad_x, grad_y)] - gradients.dx.data[getImageOffset(gradients.dx, grad_x - 1, grad_y)];
                }

                if (y == 0) {
                    y_component = gradients.dy.data[getImageOffset(gradients.dy, grad_x, grad_y)];
                } else if (y == gradients.dy.height) {
                    y_component = -gradients.dy.data[getImageOffset(gradients.dy, grad_x, grad_y)];
                } else {
                    y_component = gradients.dy.data[getImageOffset(gradients.dy, grad_x, grad_y)] - gradients.dy.data[getImageOffset(gradients.dy, grad_x, grad_y - 1)];
                }

                div_G.data[getImageOffset(div_G, x, y)] = x_component + y_component;
            }
        }

    return div_G;
}





/// <summary>
/// Solves poisson equation in form grad^2 I = div G.
/// </summary>
/// <param name="initial_solution">initial solution</param>
/// <param name="divergence_G">div G</param>
/// <param name="num_iters">number of iterations</param>
/// <returns>luminance I</returns>
ImageFloat solvePoisson(const ImageFloat& initial_solution, const ImageFloat& divergence_G, const int num_iters = 2000)
{
    // Initial solution guess.
    auto I = ImageFloat(initial_solution);

    // Another solution for the alteranting updates.
    auto I_next = ImageFloat(initial_solution);

    auto w = I.width - 1;
    auto h = I.height - 1;

    // Iterative solver.
    for (auto iter = 0; iter < num_iters; iter++)
    {
        if (iter % 500 == 0) {
            // Print progress info every 500 iteartions.
            std::cout << "[" << iter << "/" << num_iters << "] Solving Poisson equation..." << std::endl;
        }

        #pragma omp parallel for collapse(2)
        for (int x = 1; x < w; x++) {
            for (int y = 1; y < h; y++) {
                I_next.data[getImageOffset(I_next, x, y)] = (I.data[getImageOffset(I, x + 1, y)] + I.data[getImageOffset(I, x - 1, y)] + I.data[getImageOffset(I, x, y + 1)] + I.data[getImageOffset(I, x, y - 1)] - divergence_G.data[getImageOffset(divergence_G, x, y)]) / 4.0f;
            }
        }
        


        // Swaps the current and next solution so that the next iteration
        // uses the new solution as input and the previous solution as output.
        std::swap(I, I_next);
    }

    // After the last "swap", I is the latest solution.
    return I;
}

#pragma endregion Poisson editing

// Below are pre-implemented parts of the code.

#pragma region Functions applying per-channel operation to all planes of an XYZ image

/// <summary>
/// A helper function computing X and Y gradients of an XYZ image by calling getGradient() to each channel.
/// </summary>
/// <param name="image">XYZ image.</param>
/// <returns>Grad per channel.</returns>
ImageXYZGradient getGradientsXYZ(const ImageXYZ& image)
{
    return {
        getGradients(image.X),
        getGradients(image.Y),
        getGradients(image.Z),
    };
}

/// <summary>
/// A helper function computing divergence of an XYZ gradient image by calling getDivergence() to each channel.
/// </summary>
/// <param name="grad_xyz">gradients of XYZ</param>
/// <returns>div G</returns>
ImageXYZ getDivergenceXYZ(ImageXYZGradient& grad_xyz)
{
    return {
        getDivergence(grad_xyz.X),
        getDivergence(grad_xyz.Y),
        getDivergence(grad_xyz.Z),
    };
}

/// <summary>
/// Applies copySourceGradientsToTarget() per channel.
/// </summary>
/// <param name="source">source</param>
/// <param name="target">target</param>
/// <param name="source_mask">target</param>
/// <returns>gradient</returns>
ImageXYZGradient copySourceGradientsToTargetXYZ(const ImageXYZGradient& source, const ImageXYZGradient& target, const ImageFloat& source_mask)
{
    return {
        copySourceGradientsToTarget(source.X, target.X, source_mask),
        copySourceGradientsToTarget(source.Y, target.Y, source_mask),
        copySourceGradientsToTarget(source.Z, target.Z, source_mask),
    };
}

/// <summary>
/// Solves poisson equation in form grad^2 I = div G for each channel.
/// </summary>
/// <param name="divergence_G">div G</param>
/// <param name="num_iters">number of iterations</param>
/// <returns>luminance I</returns>
ImageXYZ solvePoissonXYZ(const ImageXYZ& targetXYZ, const ImageXYZ& divergenceXYZ_G, const int num_iters = 2000)
{
    return {
        solvePoisson(targetXYZ.X, divergenceXYZ_G.X, num_iters),
        solvePoisson(targetXYZ.Y, divergenceXYZ_G.Y, num_iters),
        solvePoisson(targetXYZ.Z, divergenceXYZ_G.Z, num_iters),
    };
}


#pragma endregion

#pragma region Convenience functions

/// <summary>
/// Normalizes single channel image to 0..1 range.
/// </summary>
/// <param name="image"></param>
/// <returns></returns>
ImageFloat normalizeFloatImage(const ImageFloat& image)
{
    return imageRgbToFloat(normalizeRGBImage(imageFloatToRgb(image)));
}



#pragma endregion Convenience functions