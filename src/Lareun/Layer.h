#ifndef LAYER_H
#define LAYER_H

#include <stddef.h>

typedef struct LRN_Neuron_t LRN_Neuron_t;
typedef struct LRN_Activation_t LRN_Activation_t;
typedef struct LRN_Layer_t LRN_Layer_t;

// Layer Contructor
LRN_Layer_t *LRN_Layer_new(const size_t inputCount, const size_t outputCount, LRN_Activation_t *activation);
// Layer Destructor
void LRN_Layer_delete(LRN_Layer_t *layer);

// Randomize all weights/biases in the layer
int LRN_Layer_randomize(LRN_Layer_t *layer, const float min, const float max);

// Set layer's activation
int LRN_Layer_setActivation(LRN_Layer_t *layer, LRN_Activation_t *activation);

// Get layer's input count
size_t LRN_Layer_getInputCount(LRN_Layer_t *layer);
// Get layer's neuron count
size_t LRN_Layer_getOutputCount(LRN_Layer_t *layer);
// Get layer's neurons vector
LRN_Neuron_t **LRN_Layer_getNeuronsVector(LRN_Layer_t *layer);
// Get layer's used activation
LRN_Activation_t *LRN_Layer_getActivation(LRN_Layer_t *layer);

// Layer's outputs calculation function
float *LRN_Layer_forward(LRN_Layer_t *layer, float *inputs);

#endif // LAYER_H