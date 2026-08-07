#include "Layer.h"

#include "Neuron.h"
#include "Activation.h"

#include <stdlib.h>
#include <float.h>

// Layer data structure

typedef struct LRN_Layer_t {
    LRN_Neuron_t **neurons;

    size_t inputCount;
    size_t outputCount;
    
    LRN_Activation_t *activation;
} LRN_Layer_t;


LRN_Layer_t *LRN_Layer_new(const size_t inputCount, const size_t outputCount, LRN_Activation_t *activation)
{
    if (outputCount == 0)
        return NULL; // Failure: invalid nauronCount value
    LRN_Layer_t *layer = malloc(sizeof(LRN_Layer_t));

    if (!layer)
        return NULL; // Failure: failed to allocate layer

    layer->inputCount = inputCount;
    layer->outputCount = outputCount;
    layer->activation = activation;
    layer->neurons = malloc(sizeof(LRN_Neuron_t *) * outputCount);

    if (!layer->neurons)
    {
        free(layer);
        return NULL; // Failure: failed to allocate neurons vector
    }

    for (size_t i = 0; i < outputCount; ++i)
    {
        layer->neurons[i] = LRN_Neuron_new(inputCount);

        if (!layer->neurons[i])
        {
            for (size_t j = 0; j < i; ++j)
                LRN_Neuron_delete(layer->neurons[j]);

            free(layer->neurons);
            free(layer);
            return NULL; // Failure: failed to create new neuron
        }
    }

    return layer;
}

void LRN_Layer_delete(LRN_Layer_t *layer)
{
    if (!layer)
        return; // Failure: layer doesn't exist

    for (size_t i = 0; i < layer->outputCount; ++i)
        LRN_Neuron_delete(layer->neurons[i]);

    free(layer->neurons);
    free(layer);
}


int LRN_Layer_setActivation(LRN_Layer_t* layer, LRN_Activation_t *activation)
{
    if (!layer)
        return 1; // Failure: layer doesn't exist
    layer->activation = activation;
    return 0;
}



int LRN_Layer_randomize(LRN_Layer_t *layer, float min, float max)
{
    if (!layer)
        return 1; // Failure: layer doesn't exist
    for (size_t i = 0; i < layer->outputCount; ++i)
        if(LRN_Neuron_randomize(layer->neurons[i], min, max))
            return 1; // Failure: failed to ranomized neuron
    return 0;
}



size_t LRN_Layer_getInputCount(LRN_Layer_t *layer)
{
    if (!layer || !layer->neurons)
        return 0; // Failure: layer doesn't exist
    return layer->inputCount;
}

size_t LRN_Layer_getOutputCount(LRN_Layer_t *layer)
{
    if (!layer)
        return 0; // Failure: layer doesn't exist
    return layer->outputCount;
}

LRN_Neuron_t **LRN_Layer_getNeuronsVector(LRN_Layer_t *layer)
{
    if (!layer)
        return NULL; // Failure: layer doesn't exist
    return layer->neurons;
}

LRN_Activation_t *LRN_Layer_getActivation(LRN_Layer_t *layer)
{
    if (!layer)
        return NULL; // Failure: layer doesn't exist
    return layer->activation;
}



float *LRN_Layer_forward(LRN_Layer_t *layer, float *inputs)
{
    if (!layer)
        return NULL; // Failure: layer doesn't exist
    float *outputs = malloc(sizeof(float) * layer->outputCount);

    for (size_t i = 0; i < layer->outputCount; ++i)
    {
        // compute pre-activation value
        outputs[i] = LRN_Neuron_forward(layer->neurons[i], inputs);
        if (outputs[i] == FLT_MIN)
        {
            free(outputs);
            return NULL; // Failure: failed to compute neuron's output
        }
    }

    // apply activation in-place to the outputs array
    if (layer->activation && layer->activation->activate != NULL)
        if (layer->activation->activate(outputs, outputs, layer->outputCount))
            return NULL; // Failure: failed to activate outputs 

    return outputs;
}
