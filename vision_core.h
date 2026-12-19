#ifndef VISION_CORE_H
#define VISION_CORE_H

/* 
 * Custom implementation to replace <string.h>'s memset.
 * Safely initializes raw memory blocks byte-by-byte.
 */
static inline void custom_memset(void *dest, int val, int len) {
    unsigned char *ptr = (unsigned char *)dest;
    while (len-- > 0) {
        *ptr++ = (unsigned char)val;
    }
}

// Slightly renamed function prototypes for the vision pipeline
void setup_vision_model(int width, int height);
void free_vision_model();
int detect_motion_in_frame(unsigned char *bgr_frame, int width, int height, int threshold, int alpha_percent, int min_pixels);

#endif