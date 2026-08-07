#include "Activation.h"

#include <stddef.h>
#include <math.h>



// Sigmoid

static int sigmoidActivate(float *x, float *out, const size_t count)
{
    if (x == NULL || out == NULL)
        return 1; // Failure: null args
    for (size_t i = 0; i < count; ++i)
        out[i] = 1.0f / (1.0f + expf(-x[i]));
    return 0;
}

static int sigmoidDerive(float *x, float *out, const size_t count)
{
    if (x == NULL || out == NULL)
        return 1; // Failure: null args
    for (size_t i = 0; i < count; ++i) {
        out[i] = x[i] * (1.0f - x[i]);
    }
    return 0;
}

LRN_Activation_t LRN_ActivationSigmoid = { .activate = sigmoidActivate, .derive = sigmoidDerive };



// ReLU

static int reluActivate(float *x, float *out, const size_t count)
{
    if (x == NULL || out == NULL)
        return 1; // Failure: null args
    for (size_t i = 0; i < count; ++i)
        out[i] = x[i] > 0.0f ? x[i] : 0.0f;
    return 0;
}

static int reluDerive(float *x, float *out, const size_t count)
{
    if (x == NULL || out == NULL)
        return 1; // Failure: null args
    for (size_t i = 0; i < count; ++i)
        out[i] = x[i] > 0.0f ? 1.0f : 0.0f;
    return 0;
}

LRN_Activation_t LRN_ActivationReLU = { .activate = reluActivate, .derive = reluDerive };



// Leaky ReLU

static const float a = 0.01f;

static int leakyReluActivate(float *x, float *out, const size_t count)
{
    if (x == NULL || out == NULL)
        return 1; // Failure: null args
    for (size_t i = 0; i < count; ++i)
        out[i] = x[i] > 0.0f ? x[i] : x[i] * a;
    return 0;
}

static int leakyReluDerive(float *x, float *out, const size_t count)
{
    if (x == NULL || out == NULL)
        return 1; // Failure: null args
    for (size_t i = 0; i < count; ++i)
        out[i] = x[i] > 0.0f ? 1.0f : a;
    return 0;
}

LRN_Activation_t LRN_ActivationLeakyReLU = { .activate = leakyReluActivate, .derive = leakyReluDerive };



// TanH

static int tanhActivate(float *x, float *out, const size_t count)
{
    if (x == NULL || out == NULL)
        return 1; // Failure: null args
    for (size_t i = 0; i < count; ++i)
        out[i] = tanhf(x[i]);
    return 0;
}

static int tanhDerive(float *x, float *out, const size_t count)
{
    if (x == NULL || out == NULL)
        return 1; // Failure: null args
    for (size_t i = 0; i < count; ++i)
        // Formula: d/dx(tanh) = 1 - tanh^2(x)
        out[i] = 1.0f - (x[i] * x[i]);
    return 0;
}

LRN_Activation_t LRN_ActivationTanh = { .activate = tanhActivate, .derive = tanhDerive };



// Softmax

static int softmaxActivate(float *x, float *out, const size_t count)
{
    if (x == NULL || out == NULL)
        return 1; // Failure: null args
    float max = x[0];
    for (size_t i = 1; i < count; ++i)
        if (x[i] > max)
            max = x[i];

    float sum = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        out[i] = expf(x[i] - max);
        sum += out[i];
    }

    float inv = 1.0f / sum;
    for (size_t i = 0; i < count; ++i)
        out[i] *= inv;
    return 0;
}

static int softmaxDerive(float *x, float *out, const size_t count)
{
    if (x == NULL || out == NULL)
        return 1; // Failure: null args
    for (size_t i = 0; i < count; ++i)
        out[i] = x[i] * (1.0f - x[i]);
    return 0;
}

LRN_Activation_t LRN_ActivationSoftmax = {.activate = softmaxActivate, .derive = softmaxDerive};
