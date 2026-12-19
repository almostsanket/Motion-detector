#include <stdio.h>
#include <stdlib.h>
#include "vision_core.h"

#define MAX_FRAME_DIM 16384

static unsigned char *prev_gray = NULL;
static unsigned char *curr_gray = NULL;
static unsigned char *fg_mask = NULL;
static int allocated_width = 0;
static int allocated_height = 0;
static int is_initialized = 0;

static const unsigned char FONT_5X7[8][5] = {
    {0x7F, 0x41, 0x41, 0x41, 0x3E}, // D
    {0x7F, 0x49, 0x49, 0x49, 0x41}, // E
    {0x01, 0x01, 0x7F, 0x01, 0x01}, // T
    {0x7F, 0x49, 0x49, 0x49, 0x41}, // E
    {0x3E, 0x41, 0x41, 0x41, 0x22}, // C
    {0x01, 0x01, 0x7F, 0x01, 0x01}, // T
    {0x7F, 0x49, 0x49, 0x49, 0x41}, // E
    {0x7F, 0x41, 0x41, 0x41, 0x3E}  // D
};

void free_vision_model() {
    if (prev_gray != NULL) {
        free(prev_gray);
        prev_gray = NULL;
    }
    if (curr_gray != NULL) {
        free(curr_gray);
        curr_gray = NULL;
    }
    if (fg_mask != NULL) {
        free(fg_mask);
        fg_mask = NULL;
    }
    allocated_width = 0;
    allocated_height = 0;
    is_initialized = 0;
}

void setup_vision_model(int width, int height) {
    free_vision_model();

    if (width <= 0 || height <= 0 || width > MAX_FRAME_DIM || height > MAX_FRAME_DIM) {
        return;
    }

    int mem_size = width * height;
    prev_gray = (unsigned char *)malloc((size_t)mem_size);
    curr_gray = (unsigned char *)malloc((size_t)mem_size);
    fg_mask   = (unsigned char *)malloc((size_t)mem_size);

    if (prev_gray == NULL || curr_gray == NULL || fg_mask == NULL) {
        free_vision_model();
        return;
    }

    custom_memset(prev_gray, 0, mem_size);
    custom_memset(curr_gray, 0, mem_size);
    custom_memset(fg_mask, 0, mem_size);

    allocated_width = width;
    allocated_height = height;
    is_initialized = 0;
}

static inline void set_pixel_bgr(unsigned char *bgr, int width, int height, int x, int y,
                                 unsigned char b, unsigned char g, unsigned char r) {
    if (x >= 0 && x < width && y >= 0 && y < height) {
        int idx = (y * width + x) * 3;
        bgr[idx]     = b;
        bgr[idx + 1] = g;
        bgr[idx + 2] = r;
    }
}

static void draw_box(unsigned char *bgr, int width, int height,
                     int min_x, int min_y, int max_x, int max_y, int thickness) {
    for (int t = 0; t < thickness; t++) {
        for (int x = min_x; x <= max_x; x++) {
            set_pixel_bgr(bgr, width, height, x, min_y + t, 0, 255, 0);
            set_pixel_bgr(bgr, width, height, x, max_y - t, 0, 255, 0);
        }
        for (int y = min_y; y <= max_y; y++) {
            set_pixel_bgr(bgr, width, height, min_x + t, y, 0, 255, 0);
            set_pixel_bgr(bgr, width, height, max_x - t, y, 0, 255, 0);
        }
    }
}

static void draw_detected_label(unsigned char *bgr, int width, int height,
                                int start_x, int start_y, int scale) {
    for (int c = 0; c < 8; c++) {
        for (int col = 0; col < 5; col++) {
            unsigned char col_bits = FONT_5X7[c][col];
            for (int row = 0; row < 7; row++) {
                if (col_bits & (1 << row)) {
                    for (int sy = 0; sy < scale; sy++) {
                        for (int sx = 0; sx < scale; sx++) {
                            set_pixel_bgr(bgr, width, height,
                                          start_x + (c * 6 + col) * scale + sx,
                                          start_y + row * scale + sy,
                                          0, 255, 0);
                        }
                    }
                }
            }
        }
    }
}

int detect_motion_in_frame(unsigned char *bgr_frame, int width, int height,
                           int threshold, int alpha_percent, int min_pixels) {
    (void)alpha_percent; // Kept for API compatibility; frame reference refreshes 100% each call

    if (bgr_frame == NULL || width < 3 || height < 3 ||
        width > MAX_FRAME_DIM || height > MAX_FRAME_DIM) {
        return 0;
    }

    // Auto-initialize or safely reallocate if resolution changed or setup wasn't called
    if (prev_gray == NULL || curr_gray == NULL || fg_mask == NULL ||
        width != allocated_width || height != allocated_height) {
        setup_vision_model(width, height);
        if (prev_gray == NULL || curr_gray == NULL || fg_mask == NULL) {
            return 0;
        }
    }

    if (threshold < 0) threshold = 0;
    if (threshold > 255) threshold = 255;
    if (min_pixels < 1) min_pixels = 1;

    int total_pixels = width * height;

    // Step 1: Convert current raw BGR frame to grayscale BEFORE any box/label is drawn
    for (int i = 0; i < total_pixels; i++) {
        int bgr_idx = i * 3;
        curr_gray[i] = (unsigned char)((114 * bgr_frame[bgr_idx] +
                                        587 * bgr_frame[bgr_idx + 1] +
                                        299 * bgr_frame[bgr_idx + 2]) / 1000);
    }

    // On the very first frame, store it as reference and return without drawing
    if (!is_initialized) {
        unsigned char *tmp = prev_gray;
        prev_gray = curr_gray;
        curr_gray = tmp;
        is_initialized = 1;
        return 0;
    }

    // Clear mask so border pixels never retain stale values
    custom_memset(fg_mask, 0, total_pixels);

    // Step 2: 3x3 smoothed block differencing (suppresses single-pixel sensor noise & compression jitter)
    int scaled_threshold = threshold * 9;
    for (int y = 1; y < height - 1; y++) {
        int row = y * width;
        for (int x = 1; x < width - 1; x++) {
            int idx = row + x;

            int curr_sum =
                curr_gray[idx - width - 1] + curr_gray[idx - width] + curr_gray[idx - width + 1] +
                curr_gray[idx - 1]         + curr_gray[idx]         + curr_gray[idx + 1] +
                curr_gray[idx + width - 1] + curr_gray[idx + width] + curr_gray[idx + width + 1];

            int prev_sum =
                prev_gray[idx - width - 1] + prev_gray[idx - width] + prev_gray[idx - width + 1] +
                prev_gray[idx - 1]         + prev_gray[idx]         + prev_gray[idx + 1] +
                prev_gray[idx + width - 1] + prev_gray[idx + width] + prev_gray[idx + width + 1];

            int diff = curr_sum > prev_sum ? (curr_sum - prev_sum) : (prev_sum - curr_sum);
            if (diff > scaled_threshold) {
                fg_mask[idx] = 1;
            }
        }
    }

    // Step 3: Unconditionally swap reference frame in O(1) so prev_gray is ALWAYS up to date
    unsigned char *tmp = prev_gray;
    prev_gray = curr_gray;
    curr_gray = tmp;

    // Step 4: 3x3 spatial erosion filter (eliminates minute edge shimmer & isolated clusters)
    int min_x = width, min_y = height, max_x = 0, max_y = 0;
    int fg_count = 0;

    for (int y = 1; y < height - 1; y++) {
        int row = y * width;
        for (int x = 1; x < width - 1; x++) {
            int idx = row + x;
            if (fg_mask[idx]) {
                int neighbors =
                    fg_mask[idx - width - 1] + fg_mask[idx - width] + fg_mask[idx - width + 1] +
                    fg_mask[idx - 1]                                + fg_mask[idx + 1] +
                    fg_mask[idx + width - 1] + fg_mask[idx + width] + fg_mask[idx + width + 1];

                if (neighbors >= 4) {
                    fg_count++;
                    if (x < min_x) min_x = x;
                    if (x > max_x) max_x = x;
                    if (y < min_y) min_y = y;
                    if (y > max_y) max_y = y;
                }
            }
        }
    }

    // Sudden illumination / camera flash protection
    if (fg_count > (total_pixels / 2)) {
        return 0;
    }

    // Step 5: Draw box and clamped label only when verified motion meets min_pixels
    if (fg_count >= min_pixels && min_x <= max_x && min_y <= max_y) {
        draw_box(bgr_frame, width, height, min_x, min_y, max_x, max_y, 2);

        int label_w = 96;
        int label_h = 14;
        int text_x = min_x;
        if (text_x + label_w > width) text_x = width - label_w;
        if (text_x < 0) text_x = 0;

        int text_y = (min_y >= label_h + 6) ? (min_y - label_h - 4) : (min_y + 6);
        if (text_y + label_h > height) text_y = height - label_h;
        if (text_y < 0) text_y = 0;

        draw_detected_label(bgr_frame, width, height, text_x, text_y, 2);
        return 1;
    }

    return 0;
}