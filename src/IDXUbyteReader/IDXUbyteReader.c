#include "IDXUbyteReader.h"
#include <stdlib.h>
#include <stdio.h>

static inline uint32_t swap_endian32(uint32_t val) {
    return ((val >> 24) & 0x000000FF) |
           ((val >> 8)  & 0x0000FF00) |
           ((val << 8)  & 0x00FF0000) |
           ((val << 24) & 0xFF000000);
}

// --- IDX3 (Images) Reader ---
uint8_t* getIDX3UbyteData(const char *path, uint32_t *idx1, uint32_t *idx2, uint32_t *idx3) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        perror("Error opening IDX3 file");
        return NULL;
    }

    uint32_t magic_number = 0, num_images = 0, num_rows = 0, num_cols = 0;

    fread(&magic_number, sizeof(uint32_t), 1, file);
    fread(&num_images, sizeof(uint32_t), 1, file);
    fread(&num_rows, sizeof(uint32_t), 1, file);
    fread(&num_cols, sizeof(uint32_t), 1, file);

    magic_number = swap_endian32(magic_number);
    num_images   = swap_endian32(num_images);
    num_rows     = swap_endian32(num_rows);
    num_cols     = swap_endian32(num_cols);
    if (idx1) *idx1 = num_images;
    if (idx2) *idx2 = num_rows;
    if (idx3) *idx3 = num_cols;

    if (magic_number != 0x00000803) {
        printf("Invalid IDX3 magic number! Expected 0x00000803, got 0x%08X\n", magic_number);
        fclose(file);
        return NULL;
    }

    printf("Loading Images Dataset...\n");
    printf("Number of images: %u (%ux%u pixels)\n", num_images, num_rows, num_cols);

    uint32_t total_pixels = num_images * num_rows * num_cols;
    uint8_t *pixels = (uint8_t *)malloc(total_pixels * sizeof(uint8_t));
    if (pixels == NULL) {
        printf("Memory allocation failed for pixels!\n");
        fclose(file);
        return NULL;
    }

    size_t bytes_read = fread(pixels, sizeof(uint8_t), total_pixels, file);
    printf("Successfully read %zu bytes of pixel data.\n", bytes_read);

    fclose(file);
    return pixels;
}

// --- IDX1 (Labels) Reader ---
uint8_t* getIDX1UbyteData(const char *path, uint32_t *idx1) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        perror("Error opening IDX1 file");
        return NULL;
    }

    uint32_t magic_number = 0;
    uint32_t num_items = 0;

    // Read metadata headers (Only 2 fields for 1D arrays)
    fread(&magic_number, sizeof(uint32_t), 1, file);
    fread(&num_items, sizeof(uint32_t), 1, file);

    // Correct Endianness
    magic_number = swap_endian32(magic_number);
    num_items    = swap_endian32(num_items);
    if (idx1) *idx1 = num_items;

    // Validate File Type (0x00000801)
    if (magic_number != 0x00000801) {
        printf("Invalid IDX1 magic number! Expected 0x00000801, got 0x%08X\n", magic_number);
        fclose(file);
        return NULL;
    }

    printf("Loading Labels Dataset...\n");
    printf("Number of labels: %u\n", num_items);

    // Allocate Memory (Each label is 1 byte)
    uint8_t *labels = (uint8_t *)malloc(num_items * sizeof(uint8_t));
    if (labels == NULL) {
        printf("Memory allocation failed for labels!\n");
        fclose(file);
        return NULL;
    }

    // Read all labels sequentially
    size_t bytes_read = fread(labels, sizeof(uint8_t), num_items, file);
    printf("Successfully read %zu bytes of label data.\n", bytes_read);

    fclose(file);
    return labels;
}
