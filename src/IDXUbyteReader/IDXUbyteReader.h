#ifndef IDX_UBYTE_READER
#define IDX_UBYTE_READER

#include <stdint.h>

uint8_t* getIDX3UbyteData(const char *path, uint32_t *idx1, uint32_t *idx2, uint32_t *idx3);
uint8_t* getIDX1UbyteData(const char *path, uint32_t *idx1);

#endif // IDX_UBYTE_READER