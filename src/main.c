#include "Lareun.h"
#include "IDXUbyteReader.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

float **getImageInputs(const char *path, uint32_t *imageCount, uint32_t *rows, uint32_t *cols) {
    uint8_t *pixels = getIDX3UbyteData(path, imageCount, rows, cols);
    if (!pixels)
    {
        return NULL;
    }
    float **inputs = malloc(sizeof(float *) * (*imageCount));
    if (!inputs)
    {
        return NULL;
    }
    uint32_t size = (*rows) * (*cols);
    for (uint32_t i = 0; i < *imageCount; ++i)
    {
        inputs[i] = malloc(sizeof(float) * size);
        for (uint32_t j = 0; j < size; ++j)
        {
            inputs[i][j] = pixels[i * size + j] / 255.0f;
        }
    }
    return inputs;
}

float **getDigitLabelInputs(const char *path, uint32_t *labelCount) {
    uint8_t *labels = getIDX1UbyteData(path, labelCount);
    if (!labels)
    {
        return NULL;
    }
    float **inputs = malloc(sizeof(float *) * (*labelCount));
    if (!inputs)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < *labelCount; i++)
    {
        inputs[i] = malloc(sizeof(float) * 10);
        for (char j = 0; j < 10; j++) {
            if (labels[i] == j) inputs[i][j] = 1.0;
            else inputs[i][j] = 0.0;
        }
    }
    return inputs;
}

void train()
{
    uint32_t imageCount, imageSize, rows, cols, labelCount;
    float **images = getImageInputs("res/train-images.idx3-ubyte", &imageCount, &rows, &cols);
    imageSize = rows * cols;
    float **labels = getDigitLabelInputs("res/train-labels.idx1-ubyte", &labelCount);
    
    
    LRN_Network_t *net = LRN_Network_new(2);
    LRN_Network_initLayer(net, 0, imageSize, 16, LRN_ACTIVATION_RELU);
    LRN_Network_initLayer(net, 1, 16, 10, LRN_ACTIVATION_SOFTMAX);
    LRN_Network_compile(net);
    printf("Start Training\n");
    LRN_Network_train(
        net,
        images,
        labels,
        imageCount,
        imageSize,
        10,
        10,
        0.1
    );
    printf("Network Model Trained Successfully\n");
    LRN_Network_save(net, "DigitRecognizerTest.model");
    printf("Network Model Saved Successfully\n");
    for (uint32_t i = 0; i < imageCount; ++i)
    {
        free(images[i]);
    }
    free(images);

    for (uint32_t i = 0; i < labelCount; ++i) {
        free(labels[i]);
    }
    free(labels);

    LRN_Network_delete(net);
}

void test()
{
    uint32_t imageCount, imageSize, rows, cols, labelCount;
    float **images = getImageInputs("res/t10k-images.idx3-ubyte", &imageCount, &rows, &cols);
    imageSize = rows * cols;
    uint8_t *labels = getIDX1UbyteData("res/t10k-labels.idx1-ubyte", &labelCount);
    

    LRN_Network_t *net = LRN_Network_load("DigitRecognizerTest.model");
    LRN_Network_setLayerActivation(net, 0, LRN_ACTIVATION_RELU);
    LRN_Network_setLayerActivation(net, 1, LRN_ACTIVATION_SOFTMAX);
    printf("Start Testing\n");
    uint32_t count = 0;
    for (uint32_t i = 0; i < imageCount; i++)
    {
        float *prediction = LRN_Network_forward(net, images[i]);
        int best = 0;
        
        printf("Prediction %d: \n\t[0   , 1   , 2   , 3   , 4   , 5   , 6   , 7   , 8   , 9   ]\n\t[", i + 1);
        for (char j = 0; j < 9; j++) {
            if (prediction[j] > prediction[best]) best = j;
            printf("%.2f, ", prediction[j]);
        }
        if (prediction[9] > prediction[best]) best = 9;
        if (best == labels[i]) count++;
        printf("%.2f]\n\tsolution: %d\n\tpredicted: %d\n\tstatus: %s\n", prediction[9], labels[i], best, best == labels[i] ? "Correct" : "Incorrect");
        free(prediction);
    }
    printf("Network Model Tested successfully\n");
    printf("%d/%d Correct\n", count, imageCount);
    printf("Accurency %.2f%%\n", (float)((float)count/(float)imageCount) * 100);
    for (uint32_t i = 0; i < imageCount; ++i)
    {
        free(images[i]);
    }
    free(images);
    free(labels);

    LRN_Network_delete(net);
}

int main()
{
    srand(time(0));
    test();
    return 0;
}
