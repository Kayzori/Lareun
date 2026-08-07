#include "Network.h"

#include "Neuron.h"
#include "Layer.h"

#include "Activation.h"

#include "Version.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <stdint.h>


// Netwok data structure

typedef struct LRN_Network_t {
    size_t layerCount;
    LRN_Layer_t **layers;
} LRN_Network_t;


LRN_Network_t *LRN_Network_new(size_t layerCount)
{
    if (layerCount == 0)
        return NULL; // Failure: invalide layerCount value
    LRN_Network_t *net = malloc(sizeof(LRN_Network_t));
    if (!net)
        return NULL; // Failure: failed to allocate network

    net->layerCount = layerCount;
    net->layers = calloc(layerCount, sizeof(LRN_Layer_t *));
    if (!net->layers) {
        free(net);
        return NULL; // Failure: failed to allocate layers vector
    }

    for (size_t i = 0; i < layerCount; ++i)
        net->layers[i] = NULL;

    return net;
}

void LRN_Network_delete(LRN_Network_t *network)
{
    if (!network)
        return; // Failure: network doesn't exist

    for (size_t i = 0; i < network->layerCount; ++i)
        if (network->layers[i])
            LRN_Layer_delete(network->layers[i]);

    free(network->layers);
    free(network);
}



int LRN_Network_initLayer(LRN_Network_t *network, const size_t layerIndex, const size_t inputCount, const size_t outputCount, LRN_Activation_t *activation)
{
    if (!network)
        return 1; // Failure: network doesn't exist
    if (layerIndex >= network->layerCount)
        return 1; // Failure: layerIndex out of bounds

    LRN_Layer_t *layer = LRN_Layer_new(inputCount, outputCount, activation);
    if (!layer)
        return 1; // Failure: failed to create new layer

    if (network->layers[layerIndex])
        LRN_Layer_delete(network->layers[layerIndex]);

    network->layers[layerIndex] = layer;
    return 0;
}

int LRN_Network_setLayerActivation(LRN_Network_t *network, const size_t layerIndex, LRN_Activation_t *activation)
{
    if (!network)
        return 1; // Failure: network doesn't exist
    if (layerIndex >= network->layerCount)
        return 1; // Failure: layerIndex out of bounds
    if (!network->layers[layerIndex])
        return 1; // Failure: layer doesn't exist (not initialized)
    LRN_Layer_setActivation(network->layers[layerIndex], activation);
    return 0;
}



size_t LRN_Network_getInputCount(LRN_Network_t *network)
{
    if (!network)
        return 1; // Failure: network doesn't exist
    return LRN_Layer_getInputCount(network->layers[0]);
}

size_t LRN_Network_getOutputCount(LRN_Network_t *network)
{
    if (!network)
        return 1; // Failure: network doesn't exist
    return LRN_Layer_getOutputCount(network->layers[network->layerCount - 1]);
}


size_t LRN_Network_getLayerCount(LRN_Network_t *network)
{
    if (!network)
        return 0; // Failure: network doesn't exist
    return network->layerCount;
}

LRN_Layer_t **LRN_Network_getLayers(LRN_Network_t *network)
{
    if (!network)
        return NULL; // Failure: network doesn't exist
    return network->layers;
}



int LRN_Network_randomize(LRN_Network_t *network, const float min, const float max)
{
    if (!network)
        return 1; // Failure: network doesn't exist

    for (size_t i = 0; i < network->layerCount; ++i)
        if (network->layers[i])
            if (LRN_Layer_randomize(network->layers[i], min, max))
                return 1; // Failure: failed to randomize layer
    return 0;
}



int LRN_Network_compile(LRN_Network_t *network)
{
    if (!network)
        return 1; // Failure: network doesn't exist
    for (size_t i = 0; i < network->layerCount; ++i)
        if (network->layers[i] == NULL)
            return 1; // Failure: layer doesn't exist (not initialized)
    if (LRN_Network_randomize(network, -0.5, 0.5))
        return 1; // Failure: Failed to randomize network
    return 0;
}



float *LRN_Network_forward(LRN_Network_t *network, float *input)
{
    if (!network || !input)
        return NULL; // Failure: network doesn't exist

    float *prev = input;
    float *tmp = NULL;

    for (size_t l = 0; l < network->layerCount; ++l) {
        LRN_Layer_t *layer = network->layers[l];
        if (!layer)
            return NULL; // Failure: layer doesn't exist (not initialized)

        tmp = LRN_Layer_forward(layer, prev);

        if (l > 0)
            free((void*)prev);
        prev = tmp;
    }

    return tmp;
}

// Back-probagation system in progress
int LRN_Network_backward(LRN_Network_t *network, float *input, float *output, float learnRate)
{
}


// Temporary Training function
int LRN_Network_train(
    LRN_Network_t *network,
    float **inputs,
    float **targets,
    size_t sampleCount,
    size_t inputCount,
    size_t outputCount,
    size_t epochs,
    float learningRate
)
{
    if (!network || !inputs || !targets || network->layerCount == 0)
        return 1;

    size_t layerCount = network->layerCount;

    // basic validation check: first layer input size and last layer output size
    if (!network->layers[0] || LRN_Network_getInputCount(network) != inputCount)
        return 1;
    if (!network->layers[layerCount-1] || LRN_Network_getOutputCount(network) != outputCount)
        return 1;

    /* allocate arrays used per-sample */
    float **layerOutputs = malloc(sizeof(float*) * layerCount);
    float **derivs = malloc(sizeof(float*) * layerCount);
    float **deltas = malloc(sizeof(float*) * layerCount);

    for (size_t i = 0; i < layerCount; ++i) {
        size_t n = LRN_Layer_getOutputCount(network->layers[i]);
        derivs[i] = malloc(sizeof(float) * n);
        deltas[i] = malloc(sizeof(float) * n);
        layerOutputs[i] = NULL; /* will be allocated per sample during forward */
    }

    for (size_t e = 0; e < epochs; ++e) {
        printf("Epoch %zu/%zu start\n", e + 1, epochs);
        fflush(stdout);
        for (size_t s = 0; s < sampleCount; ++s) {
            fflush(stdout);
            float *in = inputs[s];
            float *target = targets[s];

            /* forward: compute and store outputs for each layer */
            float *prev = in;
            for (size_t l = 0; l < layerCount; ++l) {
                if (layerOutputs[l]) { free(layerOutputs[l]); layerOutputs[l] = NULL; }
                layerOutputs[l] = LRN_Layer_forward(network->layers[l], prev);
                if (!layerOutputs[l]) {
                    fprintf(stderr, "LRN_Layer_forward returned NULL at layer %zu sample %zu\n", l, s);
                    return 1;
                }
                prev = layerOutputs[l];
            }

            /* compute derivatives for each layer (based on activated outputs) */
            for (size_t l = 0; l < layerCount; ++l) {
                LRN_Layer_t *layer = network->layers[l];
                size_t n = LRN_Layer_getOutputCount(layer);
                LRN_Activation_t *activation = LRN_Layer_getActivation(layer);
                if (activation && activation->derive)
                    activation->derive(layerOutputs[l], derivs[l], n);
                else {
                    /* default: derivative = 1 (useful for linear activation) */
                    for (size_t i = 0; i < n; ++i) derivs[l][i] = 1.0f;
                }
            }


            /* output layer delta */
            LRN_Layer_t *outLayer = network->layers[layerCount-1];
            if (LRN_Layer_getActivation(outLayer)) {
                /* For softmax output layers with MSE loss, use the full softmax Jacobian.
                   delta_j = y_j * (err_j - sum_k(err_k * y_k)) */
                float weightedErrorSum = 0.0f;
                for (size_t k = 0; k < LRN_Layer_getOutputCount(outLayer); ++k) {
                    float out = layerOutputs[layerCount-1][k];
                    float err = out - target[k];
                    weightedErrorSum += err * out;
                }

                for (size_t j = 0; j < LRN_Layer_getOutputCount(outLayer); ++j) {
                    float out = layerOutputs[layerCount-1][j];
                    float err = out - target[j];
                    deltas[layerCount-1][j] = out * (err - weightedErrorSum);
                }
            } else {
                for (size_t j = 0; j < LRN_Layer_getOutputCount(outLayer); ++j) {
                    float out = layerOutputs[layerCount-1][j];
                    float err = out - target[j]; /* MSE derivative w.r.t. output */
                    deltas[layerCount-1][j] = err * derivs[layerCount-1][j];
                }
            }

            /* backpropagate deltas for hidden layers */
            for (int l = (int)layerCount - 2; l >= 0; --l) {
                LRN_Layer_t *layer = network->layers[l];
                LRN_Layer_t *next = network->layers[l+1];
                for (size_t j = 0; j < LRN_Layer_getOutputCount(layer); ++j) {
                    float sum = 0.0f;
                    for (size_t k = 0; k < LRN_Layer_getOutputCount(next); ++k) {
                        /* weight from neuron j in layer l to neuron k in next layer is next->neurons[k]->weights[j] */
                        sum += LRN_Neuron_getWeightsVector(LRN_Layer_getNeuronsVector(next)[k])[j] * deltas[l+1][k];
                    }
                    deltas[l][j] = derivs[l][j] * sum;
                }
            }


            /* update weights and biases */
            for (size_t l = 0; l < layerCount; ++l) {
                LRN_Layer_t *layer = network->layers[l];
                const float *inputs_for_layer = (l == 0) ? in : layerOutputs[l-1];
                for (size_t j = 0; j < LRN_Layer_getOutputCount(layer); ++j) {
                    LRN_Neuron_t *n = LRN_Layer_getNeuronsVector(layer)[j];
                    for (size_t i = 0; i < LRN_Neuron_getInputCount(n); ++i) {
                        /* gradient = delta_j * input_i */
                        LRN_Neuron_getWeightsVector(n)[i] -= learningRate * deltas[l][j] * inputs_for_layer[i];
                    }
                    LRN_Neuron_setBias(n, LRN_Neuron_getBias(n) - learningRate * deltas[l][j]);
                }
            }

            /* free per-sample layer outputs */
            for (size_t l = 0; l < layerCount; ++l) {
                if (layerOutputs[l]) { free(layerOutputs[l]); layerOutputs[l] = NULL; }
            }
        }
    }

    /* cleanup */
    for (size_t l = 0; l < layerCount; ++l) {
        free(derivs[l]);
        free(deltas[l]);
    }
    free(layerOutputs);
    free(derivs);
    free(deltas);
    return 0;
}

int LRN_Network_save(LRN_Network_t *network, const char *path)
{
    if (!network)
        return 1; // Failure: network doesn't exist

    if (!path)
        return 1; // Failure: path doesn't exist
    
    FILE *f = fopen(path, "wb");
    if (!f)
        return 1; // Failure: failed to open file

    // header: magic + version
    const char magic[3] = "LRN";
    uint32_t version = LAREUN_API_VERSION;
    if (fwrite(magic, 1, 3, f) != 3)
    {
        fclose(f);
        return 1; // Failure: failed to write magic
    }
    if (fwrite(&version, sizeof(version), 1, f) != 1)
    {
        fclose(f);
        return 1; // Failure: failed to write version
    }

    // write layer count
    if (fwrite(&network->layerCount, sizeof(network->layerCount), 1, f) != 1)
    {
        fclose(f);
        return 1; // Failure: failed to write layer count
    }

    // write network layers data
    for (size_t l = 0; l < network->layerCount; ++l)
    {
        LRN_Layer_t *layer = network->layers[l];
        if (!layer)
        {
            fclose(f);
            return 1; // Failure: layer doesn't exist (not initialized)
        }

        // write layer's input count
        size_t inputCount = LRN_Layer_getInputCount(layer);
        if (fwrite(&inputCount, sizeof(inputCount), 1, f) != 1)
        {
            fclose(f);
            return 1; // Failure: failed to write inputCount
        }

        // write layer's output count
        size_t outputCount = LRN_Layer_getOutputCount(layer);
        if (fwrite(&outputCount, sizeof(outputCount), 1, f) != 1)
        {
            fclose(f);
            return 1; // Failure: failed to write outputCount
        }
        
        // write layer neurons data
        for (size_t j = 0; j < outputCount; ++j)
        {
            LRN_Neuron_t *neuron = LRN_Layer_getNeuronsVector(layer)[j];
            if (fwrite(LRN_Neuron_getWeightsVector(neuron), sizeof(float), LRN_Neuron_getInputCount(neuron), f) != LRN_Neuron_getInputCount(neuron))
            {
                fclose(f);
                return 1; // Failure: failed to write weight vector
            }
            float bias = LRN_Neuron_getBias(neuron);
            if (fwrite(&bias, sizeof(float), 1, f) != 1)
            {
                fclose(f);
                return 1; // Failure: failed to write bias
            }
        }
    }

    fclose(f);
    return 0;
}

LRN_Network_t *LRN_Network_load(const char *path)
{
    if (!path)
        return NULL;

    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;

    // Check header: magic + version
    char magic[3];
    if (fread(magic, 1, 3, f) != 3)
    {
        fclose(f);
        return NULL;
    }
    if (memcmp(magic, "LRN", 3) != 0)
    {
        fclose(f);
        return NULL;
    }

    uint32_t version = 0;
    if (fread(&version, sizeof(version), 1, f) != 1)
    {
        fclose(f);
        return NULL;
    }
    if (version != LAREUN_API_VERSION)
    {
        fclose(f);
        return NULL;
    }

    // Load network's layer count
    size_t layerCount = 0;
    if (fread(&layerCount, sizeof(layerCount), 1, f) != 1)
    {
        fclose(f);
        return NULL;
    }

    LRN_Network_t *net = LRN_Network_new(layerCount);
    if (!net)
    {
        fclose(f);
        return NULL;
    }

    // Load network's layers
    for (size_t l = 0; l < layerCount; ++l)
    {
        // Load layer's input and output count
        size_t inputCount = 0;
        if (fread(&inputCount, sizeof(inputCount), 1, f) != 1)
        {
            LRN_Network_delete(net);
            fclose(f);
            return NULL;
        }
        size_t outputCount = 0;
        if (fread(&outputCount, sizeof(outputCount), 1, f) != 1)
        {
            LRN_Network_delete(net);
            fclose(f);
            return NULL;
        }
        

        LRN_Layer_t *layer = LRN_Layer_new(inputCount, outputCount, NULL);
        if (!layer)
        {
            LRN_Network_delete(net);
            fclose(f);
            return NULL;
        }

        // Load layer's neurons
        for (size_t j = 0; j < outputCount; ++j)
        {
            // Load neuron's weights and bias
            LRN_Neuron_t *n = LRN_Layer_getNeuronsVector(layer)[j];
            if (fread(LRN_Neuron_getWeightsVector(n), sizeof(float), LRN_Neuron_getInputCount(n), f) != LRN_Neuron_getInputCount(n))
            {
                LRN_Network_delete(net);
                fclose(f);
                return NULL;
            }
            float bias = LRN_Neuron_getBias(n);
            if (fread(&bias, sizeof(float), 1, f) != 1)
            {
                LRN_Network_delete(net);
                fclose(f);
                return NULL;
            }
        }

        net->layers[l] = layer;
    }

    fclose(f);
    return net;
}
