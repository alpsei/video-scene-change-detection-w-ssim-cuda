#include "../include/cuda_kernels.h"

__global__ void ssim_kernel(unsigned char* onceki_kare, unsigned char* simdiki_kare, float* ssim_haritasi, int genislik, int yukseklik)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;

    if(x < genislik && y < yukseklik)
    {
        float toplam_eski = 0.0f;
        float toplam_yeni = 0.0f;
        int sayac = 0;

        for(int i = 0; i < 11; i++){
            for(int j = 0; j < 11; j++){
                int komsu_x = x + j;
                int komsu_y = y + i;

                if(komsu_x >= 0 && komsu_x < genislik && komsu_y >= 0 && komsu_y < yukseklik)
                {
                    int komsu_indeks = komsu_y * genislik + komsu_x;
                    toplam_eski += onceki_kare[komsu_indeks];
                    toplam_yeni += simdiki_kare[komsu_indeks];
                    sayac++;
                }
            }
        }

        float ort_eski = toplam_eski / sayac;
        float ort_yeni = toplam_yeni / sayac;

        float varyans_eski = 0.0f;
        float varyans_yeni = 0.0f;
        float kovaryans_ortak = 0.0f;

        for(int i = 0; i < 11; i++){
            for(int j = 0; j < 11; j++){
                int komsu_x = x + j;
                int komsu_y = y + i;

                if(komsu_x >= 0 && komsu_x < genislik && komsu_y >= 0 && komsu_y < yukseklik)
                {
                    int komsu_indeks = komsu_y * genislik + komsu_x;
                    float fark_eski = onceki_kare[komsu_indeks] - ort_eski;
                    float fark_yeni = simdiki_kare[komsu_indeks] - ort_yeni;

                    varyans_eski += fark_eski * fark_eski;
                    varyans_yeni += fark_yeni * fark_yeni;
                    kovaryans_ortak += fark_eski * fark_yeni; 
                }
            }
        }
        varyans_eski = varyans_eski / sayac;
        varyans_yeni = varyans_yeni / sayac;
        kovaryans_ortak = kovaryans_ortak / sayac;

        float pay = (2.0f * ort_eski * ort_yeni + C1) * (2.0f * kovaryans_ortak + C2);
        float payda = (ort_eski * ort_eski + ort_yeni * ort_yeni + C1) * (varyans_eski + varyans_yeni + C2);

        ssim_haritasi[y * genislik + x] = pay / payda;
    }
}

void run_ssim_kernel(unsigned char* onceki_kare, unsigned char* simdiki_kare, float* ssim_haritasi, int genislik, int yukseklik)
{
    dim3 blocks(16, 16);
    dim3 grids((genislik + blocks.x - 1) / blocks.x, (yukseklik + blocks.y - 1) / blocks.y);
    ssim_kernel<<<grids, blocks>>>(onceki_kare, simdiki_kare, ssim_haritasi, genislik, yukseklik);
}