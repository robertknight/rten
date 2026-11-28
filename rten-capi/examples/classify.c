/*
 * classify.c - Classify an image using an ImageNet model and the rten C API.
 *
 * Runs MobileNetV2 on a test image and prints the most likely classes.
 *
 * See the README for how to download the model, image and stb_image.h, then
 * build and run the example.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "rten.h"

#define MODEL_PATH "mobilenetv2-12.onnx"
#define IMAGE_PATH "dog.jpg"

#define SIZE 224
#define NUM_CLASSES 1000
#define TOP_K 5

/* Per-channel normalization constants used when training ImageNet models. */
static const float IMAGENET_MEAN[3] = {0.485f, 0.456f, 0.406f};
static const float IMAGENET_STD[3] = {0.229f, 0.224f, 0.225f};

/* Names of the ImageNet classes this example is expected to predict. Other
 * classes are reported as "other". */
static const struct {
    int id;
    const char *name;
} LABELS[] = {
    {231, "collie"},
    {248, "Eskimo dog"},
    {250, "Siberian husky"},
    {257, "Great Pyrenees"},
    {258, "Samoyed"},
    {259, "Pomeranian"},
    {260, "chow"},
    {261, "keeshond"},
    {270, "white wolf"},
    {279, "Arctic fox"},
};

static const char *label_name(int id) {
    for (size_t i = 0; i < sizeof(LABELS) / sizeof(LABELS[0]); i++) {
        if (LABELS[i].id == id) return LABELS[i].name;
    }
    return "other";
}

/* Compute the weights of the source pixels that contribute to output pixel
 * `i`, when resizing a row or column from `in_size` to `out_size` pixels.
 *
 * This uses a triangle (bilinear) filter which is widened when downscaling,
 * so that every source pixel contributes. This matches PIL's bilinear resize.
 * `weights` must have space for `in_size` entries. Returns the number of
 * weights and sets `*start` to the index of the first source pixel. */
static int filter_weights(int in_size, int out_size, int i, float *weights, int *start) {
    float scale = (float)in_size / out_size;
    float support = scale > 1.0f ? scale : 1.0f;
    float center = (i + 0.5f) * scale;

    int lo = (int)(center - support + 0.5f);
    int hi = (int)(center + support + 0.5f);
    lo = lo < 0 ? 0 : lo;
    hi = hi > in_size ? in_size : hi;

    float sum = 0.0f;
    for (int x = lo; x < hi; x++) {
        float w = 1.0f - fabsf((x - center + 0.5f) / support);
        weights[x - lo] = w > 0.0f ? w : 0.0f;
        sum += weights[x - lo];
    }
    for (int x = lo; x < hi; x++) {
        weights[x - lo] /= sum;
    }
    *start = lo;
    return hi - lo;
}

/* Convert an RGB image to a normalized CHW float tensor of size
 * `SIZE x SIZE`.
 *
 * The image is resized so that its shorter side is `SIZE / 0.875` pixels,
 * then center-cropped to `SIZE x SIZE`, matching the standard ImageNet
 * evaluation transform.
 *
 * Returns 0 on success or -1 if memory allocation fails. */
static int preprocess(const unsigned char *rgb, int width, int height, float *out) {
    int short_side = width < height ? width : height;
    float scale = (SIZE / 0.875f) / short_side;
    int resized_width = (int)roundf(width * scale);
    int resized_height = (int)roundf(height * scale);
    int left = (resized_width - SIZE) / 2;
    int top = (resized_height - SIZE) / 2;

    /* Resize horizontally into `rows` (height x SIZE x 3), then vertically
     * into `out`. */
    float *rows = malloc((size_t)height * SIZE * 3 * sizeof(float));
    float *weights = malloc((size_t)(width > height ? width : height) * sizeof(float));
    if (!rows || !weights) {
        free(rows);
        free(weights);
        return -1;
    }

    for (int x = 0; x < SIZE; x++) {
        int start;
        int n = filter_weights(width, resized_width, x + left, weights, &start);
        for (int y = 0; y < height; y++) {
            const unsigned char *src = rgb + ((size_t)y * width + start) * 3;
            float *dst = rows + ((size_t)y * SIZE + x) * 3;
            dst[0] = dst[1] = dst[2] = 0.0f;
            for (int k = 0; k < n; k++) {
                for (int c = 0; c < 3; c++) {
                    dst[c] += weights[k] * src[k * 3 + c];
                }
            }
        }
    }

    for (int y = 0; y < SIZE; y++) {
        int start;
        int n = filter_weights(height, resized_height, y + top, weights, &start);
        for (int x = 0; x < SIZE; x++) {
            for (int c = 0; c < 3; c++) {
                float value = 0.0f;
                for (int k = 0; k < n; k++) {
                    value += weights[k] * rows[((size_t)(start + k) * SIZE + x) * 3 + c];
                }
                value /= 255.0f;
                out[(c * SIZE + y) * SIZE + x] = (value - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
    }

    free(rows);
    free(weights);
    return 0;
}

/* Convert `len` logits to probabilities. */
static void softmax(const float *logits, float *probs, size_t len) {
    float max = logits[0];
    for (size_t i = 1; i < len; i++) {
        if (logits[i] > max) max = logits[i];
    }
    float sum = 0.0f;
    for (size_t i = 0; i < len; i++) {
        probs[i] = expf(logits[i] - max);
        sum += probs[i];
    }
    for (size_t i = 0; i < len; i++) {
        probs[i] /= sum;
    }
}

/* Print an error message and free the error. */
static void report_error(const char *context, RtenError *err) {
    fprintf(stderr, "%s: %s\n", context, rten_error_message(err));
    rten_error_free(err);
}

int main(void) {
    int exit_code = 1;
    RtenError *err = NULL;
    RtenModel *model = NULL;
    RtenValue *input = NULL;
    RtenValue *output = NULL;
    unsigned char *rgb = NULL;
    float *pixels = NULL;

    if (rten_model_load_file(MODEL_PATH, NULL, &model, &err) != RTEN_STATUS_OK) {
        report_error("Failed to load model", err);
        goto cleanup;
    }

    /* Load the image as 8-bit RGB and convert it to the model's input
     * format. */
    int width, height, channels;
    rgb = stbi_load(IMAGE_PATH, &width, &height, &channels, 3);
    if (!rgb) {
        fprintf(stderr, "Failed to load image: %s\n", stbi_failure_reason());
        goto cleanup;
    }
    pixels = malloc(3 * SIZE * SIZE * sizeof(float));
    if (!pixels || preprocess(rgb, width, height, pixels) != 0) {
        fprintf(stderr, "Out of memory\n");
        goto cleanup;
    }

    /* Create a tensor view from the pixel buffer. */
    const size_t input_shape[] = {1, 3, SIZE, SIZE};
    if (rten_value_new_borrowed(RTEN_DATA_TYPE_FLOAT32, input_shape, 4, pixels,
                                3 * SIZE * SIZE * sizeof(float), &input,
                                &err) != RTEN_STATUS_OK) {
        report_error("Failed to create input", err);
        goto cleanup;
    }

    /* Run the model and convert the output logits to probabilities. */
    const char *input_names[] = {"input"};
    const RtenValue *inputs[] = {input};
    const char *output_names[] = {"output"};
    if (rten_model_run(model, input_names, inputs, 1, output_names, &output, 1, NULL, &err) !=
        RTEN_STATUS_OK) {
        report_error("Model run failed", err);
        goto cleanup;
    }

    if (rten_value_dtype(output) != RTEN_DATA_TYPE_FLOAT32 ||
        rten_value_len(output) != NUM_CLASSES) {
        fprintf(stderr, "Unexpected output type or shape\n");
        goto cleanup;
    }

    float probs[NUM_CLASSES];
    softmax(rten_value_data(output), probs, NUM_CLASSES);

    /* Print the top classes, by repeatedly finding and clearing the most
     * likely remaining class. */
    printf("Predictions for %s:\n", IMAGE_PATH);
    for (int k = 0; k < TOP_K; k++) {
        int best = 0;
        for (int i = 1; i < NUM_CLASSES; i++) {
            if (probs[i] > probs[best]) best = i;
        }
        printf("  %s: %.3f\n", label_name(best), probs[best]);
        probs[best] = -1.0f;
    }

    exit_code = 0;

cleanup:
    rten_value_free(output);
    rten_value_free(input);
    free(pixels);
    stbi_image_free(rgb);
    rten_model_free(model);

    return exit_code;
}
