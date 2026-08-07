#ifndef NETWORK_H
#define NETWORK_H

#include <stddef.h>

typedef struct LRN_Activation_t LRN_Activation_t;
typedef struct LRN_Layer_t LRN_Layer_t;
typedef struct LRN_Network_t LRN_Network_t;
typedef struct LRN_Optimizer_t LRN_Optimizer_t;

// Network Constructor
LRN_Network_t *LRN_Network_new(size_t layerCount);
// Network Destructor
void LRN_Network_delete(LRN_Network_t *network);



// Initilize a layer at index (0-based). Returns 0 on success, non-zero on error.
int LRN_Network_initLayer(LRN_Network_t *network, const size_t layerIndex, const size_t inputCount, const size_t neuronCount, LRN_Activation_t *activation);

// Set a activation on a layer at index (0-based). Returns 0 on success, non-zero on error.
int LRN_Network_setLayerActivation(LRN_Network_t *network, const size_t layerIndex, LRN_Activation_t *activation);



// Randomize all weights/biases in the network
int LRN_Network_randomize(LRN_Network_t *network, const float min, const float max);


// Get network's input count
size_t LRN_Network_getInputCount(LRN_Network_t *network);
// Get network's output count
size_t LRN_Network_getOutputCount(LRN_Network_t *network);
// Get network's layer count
size_t LRN_Network_getLayerCount(LRN_Network_t *network);
// Get network's layers vector
LRN_Layer_t **LRN_Network_getLayers(LRN_Network_t* network);



// Handle the network validations and initializations:
// - Check layers validations and initialization.
// - Initialize the weights and biases randomly in range [-0.5, 0.5] by calling LRN_Network_randomize function.
// - Returns 0 on success, 1 on failure.
int LRN_Network_compile(LRN_Network_t *network);



// Forward-probagation: (predict output from given input and network model)
// - returns a newly malloc'd array with outputs for the final layer, caller must free

float *LRN_Network_forward(LRN_Network_t *network, float *input);

// Backward-probagation: (train network model from given input and final output)
//
// - network: the network model to train
// - input: the input vector (should be the same size as the first layer's inputCount)
// - output: the final output vector (should be the same size as the last layer's neuronCount)
// - learnRate: learn progression for the process
// 
// returns 0 on success, 1 on failure.
// !! THIS FUNCTION DOESN'T WORK !!
int LRN_Network_backward(LRN_Network_t *network, float *input, float *output, float learnRate);

/*
 Train with simple SGD/backpropagation.
 - inputs: array of pointers to input arrays (length = sampleCount)
 - targets: array of pointers to target output arrays (length = sampleCount)
 - sampleCount: number of training examples
 - inputSize: length of each input vector (must match network first-layer inputCount)
 - outputSize: length of each target vector (must match last-layer neuronCount)
 - epochs: number of passes over the dataset
 - learningRate: SGD learning rate
*/
int LRN_Network_train(
    LRN_Network_t *network,
    float **inputs,
    float **targets,
    size_t sampleCount,
    size_t inputCount,
    size_t outputCount,
    size_t epochs,
    float learningRate
);



// Save the entier network informations including the layers, neurons's weights and biases
// - this function doesn't save the activation layer used on the network!
int LRN_Network_save(LRN_Network_t *network, const char *path);

// Load the entier network informations including the layers, neurons's weights and biases
// - this function doesn't load the activation layer used on the network!
LRN_Network_t *LRN_Network_load(const char *path);

#endif // NETWORK_H
