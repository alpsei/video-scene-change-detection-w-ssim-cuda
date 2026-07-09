#ifndef CUDA_KERNELS_H
#define CUDA_KERNELS_H

#include <cuda_runtime.h>

#define C1 6.5025f
#define C2 58.5225f

void run_ssim_kernel(unsigned char* onceki_kare, unsigned char* simdiki_kare, float* ssim_haritasi, int genislik, int yukseklik, dim3 grids, dim3 blocks);

#endif