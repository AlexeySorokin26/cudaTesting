#pragma once

#include <cuda_runtime.h>

__global__ void TestKernel();

void RunAddKernel(int* devA, int* devB, int* devC, const int N);

void Add(int* a, int* b, int* c, const int N);

__global__ void AddKernel(int* a, int* b, int* c, const int N);

__global__ void Dot(float* a, float* b, float* c, const int N);

void CountHistoGPU(int* devA, int* devBins, const int N, const int DIM);
__global__ void CountHistoGPUKernel(int* a, int* bins, const int N, const int DIM);

void CountHistoFasterGPU(int* devA, int* devBins, const int N, const int DIM);
__global__ void CountHistoFasterGPUKernel(int* a, int* bins, const int N, const int DIM);