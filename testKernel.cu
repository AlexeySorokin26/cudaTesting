#include "testKernel.h"

#include <cstdio>

__global__ void CountHistoGPUKernel(int* a, int* bins, const int N, const int DIM) {
	int tid = threadIdx.x + blockIdx.x * blockDim.x;
	while (tid < N) {
		atomicAdd(&bins[a[tid]], 1);
		tid += blockDim.x * gridDim.x;
	}
}

void CountHistoGPU(int* devA, int* devBins, const int N, const int DIM) {
	CountHistoGPUKernel << < (N + 255) / 256, 256 >> > (devA, devBins, N, DIM);
	cudaDeviceSynchronize();
}

__global__ void CountHistoGPUFasterKernel(int* a, int* bins, const int N, const int DIM) {
	__shared__ int sharedBins[256];
	sharedBins[threadIdx.x] = 0;
	__syncthreads();

	int tid = threadIdx.x + blockIdx.x * blockDim.x;
	while (tid < N) {
		atomicAdd(&sharedBins[a[tid]], 1);
		tid += blockDim.x * gridDim.x;
	}
	
	__syncthreads();
	atomicAdd(&bins[threadIdx.x], sharedBins[threadIdx.x]);
}

void CountHistoFasterGPU(int* devA, int* devBins, const int N, const int DIM) {
	CountHistoGPUFasterKernel << < (N + 255) / 256, 256 >> > (devA, devBins, N, DIM);
	cudaDeviceSynchronize();
}


__global__ void TestKernel() {
	printf("Hello from GPU! Thread %d\\n", threadIdx.x);
}

void RunAddKernel(int* devA, int* devB, int* devC, const int N) {
	AddKernel << <N, 1 >> > (devA, devB, devC, N);
	cudaDeviceSynchronize();
}

void Add(int* a, int* b, int* c, const int N) {
	int tid = 0;
	while (tid < N) {
		c[tid] = a[tid] + b[tid];
		tid += 1;
	}
}

__global__ void AddKernel(int* a, int* b, int* c, const int N) {
	int tid = threadIdx.x + blockIdx.x * blockDim.x;
	while (tid < N) {
		c[tid] = a[tid] + b[tid];
		tid += blockDim.x * gridDim.x;
		printf("current block %d \n", tid);
	}
}

const int THREADS_PER_BLOCK = 256;

__global__ void Dot(float* a, float* b, float* c, const int N) {
	__shared__ float cache[THREADS_PER_BLOCK];
	int tid = threadIdx.x + blockIdx.x * blockDim.x;
	int cacheIndex = threadIdx.x;
	float tmp = 0;
	while (tid < N) {
		tmp += a[tid] * b[tid];
		tid += blockDim.x * gridDim.x;
	}

	cache[cacheIndex] = tmp;

	__syncthreads();

	int i = blockDim.x / 2;
	while (i != 0) {
		if (cacheIndex < i)
			cache[cacheIndex] += cache[cacheIndex + i];
		__syncthreads();
		i /= 2;
	}

	if (cacheIndex == 0)
		c[blockIdx.x] = cache[0];
}