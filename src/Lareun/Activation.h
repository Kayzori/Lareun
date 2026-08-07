#ifndef LAYER_ACTIVATION_H
#define LAYER_ACTIVATION_H

#include <stddef.h>

// Open struct for custom activation

typedef struct LRN_Activation_t
{
    int (*activate) (float *x, float *out, const size_t count);
    int (*derive) (float *x, float *out, const size_t count);
} LRN_Activation_t;

// Predefined activation instances

extern LRN_Activation_t     LRN_ActivationSigmoid;
extern LRN_Activation_t     LRN_ActivationReLU;
extern LRN_Activation_t     LRN_ActivationLeakyReLU;
extern LRN_Activation_t     LRN_ActivationTanh;
extern LRN_Activation_t     LRN_ActivationSoftmax;

#define LRN_ACTIVATION_SIGMOID      &LRN_ActivationSigmoid
#define LRN_ACTIVATION_RELU         &LRN_ActivationReLU
#define LRN_ACTIVATION_LEAKY_RELU   &LRN_ActivationLeakyReLU
#define LRN_ACTIVATION_TANH         &LRN_ActivationTanh
#define LRN_ACTIVATION_SOFTMAX      &LRN_ActivationSoftmax

#endif // LAYER_ACTIVATION_H
