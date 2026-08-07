#ifndef NEURON_H
#define NEURON_H

#include <stddef.h>

typedef struct LRN_Neuron_t LRN_Neuron_t;

// Neuron Constructor
LRN_Neuron_t *LRN_Neuron_new(const size_t inputCount);
// Neuron Destructor
void LRN_Neuron_delete(LRN_Neuron_t *neuron);

// Randomize all weights and bias
int LRN_Neuron_randomize(LRN_Neuron_t *neuron, const float min, const float max);

// Set neuron's bias
int LRN_Neuron_setBias(LRN_Neuron_t *neuron, const float newBias);

// Get neuron's input count
size_t LRN_Neuron_getInputCount(LRN_Neuron_t *neuron);
// Get neuron's weights vector
float *LRN_Neuron_getWeightsVector(LRN_Neuron_t *neuron);
// Get neuron's bias
float LRN_Neuron_getBias(LRN_Neuron_t *neuron);
// Get neuron's output
float LRN_Neuron_getOutput(LRN_Neuron_t *neuron);

// Neuron's output calculation function
float LRN_Neuron_forward(LRN_Neuron_t *neuron, float *inputs);

#endif // NEURON_H