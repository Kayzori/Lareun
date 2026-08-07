#include "Neuron.h"

#include <stdlib.h>
#include <math.h>
#include <float.h>



#define randf(min, max) ((min) + ((float)rand() / (float)RAND_MAX) * ((max) - (min)))


// Neuron data structure

typedef struct LRN_Neuron_t {
    size_t inputCount;

    // Weight for each input
    float *weights;
    // Unique bias
    float bias;

    // The Neuron activation output controled by the layer
    float output;

    // Save the previous backprobagation delta
    float delta;
} LRN_Neuron_t;



LRN_Neuron_t *LRN_Neuron_new(const size_t inputCount)
{
    if (inputCount == 0)
        return NULL; // Failure: invalid inputCount value
    LRN_Neuron_t *neuron = malloc(sizeof(LRN_Neuron_t));

    if (!neuron)
        return NULL; // Failure: failed to allocate neuron

    neuron->inputCount = inputCount;
    neuron->weights = malloc(sizeof(float) * inputCount);

    if (!neuron->weights)
    {
        free(neuron);
        return NULL; // Failure: failed to allocate weights vector
    }

    neuron->bias = 0.0f;
    neuron->output = 0.0f;
    neuron->delta = 0.0f;

    return neuron;
}

void LRN_Neuron_delete(LRN_Neuron_t *neuron)
{
    if (!neuron)
        return; // Failure: neuron doesn't exist

    free(neuron->weights);
    free(neuron);
}



int LRN_Neuron_randomize(LRN_Neuron_t *neuron, const float min, const float max)
{
    if (!neuron)
        return 1; // Failure: neuron doesn't exist

    for (size_t i = 0; i < neuron->inputCount; ++i)
        neuron->weights[i] = randf(min, max);
    neuron->bias = randf(min, max);

    return 0;
}

int LRN_Neuron_setBias(LRN_Neuron_t *neuron, const float newBias)
{
    if (!neuron)
        return 1; // Failure: neuron doesn't exist
    neuron->bias = newBias;
    return 0;
}

size_t LRN_Neuron_getInputCount(LRN_Neuron_t *neuron)
{
    if (!neuron)
        return 0; // Failure: neuron doesn't exist
    return neuron->inputCount;
}

float *LRN_Neuron_getWeightsVector(LRN_Neuron_t *neuron)
{
    if (!neuron)
        return NULL; // Failure: neuron doesn't exist
    return neuron->weights;
}

float LRN_Neuron_getBias(LRN_Neuron_t *neuron)
{
    if (!neuron)
        return FLT_MIN; // Failure: neuron doesn't exist
    return neuron->bias;
}

float LRN_Neuron_getOutput(LRN_Neuron_t *neuron)
{
    if (!neuron)
        return FLT_MIN; // Failure: neuron doesn't exist
    return neuron->output;
}



float LRN_Neuron_forward(LRN_Neuron_t *neuron, float *inputs)
{
    if (!neuron)
        return FLT_MIN; // Failure: neuron doesn't exist
    float sum = neuron->bias;

    for (size_t i = 0; i < neuron->inputCount; ++i)
        sum += inputs[i] * neuron->weights[i];

    neuron->output = sum;

    return neuron->output;
}