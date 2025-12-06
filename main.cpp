#include "testKernel.h"
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {

	cudaEvent_t start, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start, 0);

	const int N = 256 * 100;
	const int DIM = 100;
	int a[N];
	for (int i = 0; i < N; ++i) {
		a[i] = rand() % DIM;
	}
	int bins[DIM];
	for (int i = 0; i < DIM; ++i) {
		bins[i] = 0;
	}

	int* devA, * devBins;

	cudaMalloc((void**)&devA, N * sizeof(int));
	cudaMalloc((void**)&devBins, DIM * sizeof(int));

	cudaMemcpy(devA, a, N * sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(devBins, bins, DIM * sizeof(int), cudaMemcpyHostToDevice);

	// Launch kernel
	//CountHistoFasterGPU(devA, devBins, N, DIM);
	CountHistoGPU(devA, devBins, N, DIM);

	int hostBins[DIM];
	cudaMemcpy(hostBins, devBins, DIM * sizeof(int), cudaMemcpyDeviceToHost);

	cudaEventRecord(stop, 0);
	cudaEventSynchronize(stop);
	float elapsedTime;
	cudaEventElapsedTime(&elapsedTime, start, stop);

	printf("Elapsed time: %f ms\n", elapsedTime);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);

	cudaFree(devA);
	cudaFree(devBins);

	// Count histogram on CPU
	for (int i = 0; i < N; ++i) {
		bins[a[i]]++;
	}

	// Check results
	for (int i = 0; i < DIM; ++i) {
		if (hostBins[i] != bins[i]) {
			printf("Mismatch at bin %d: GPU %d, CPU %d\n", i, hostBins[i], bins[i]);
		}
	}


}

