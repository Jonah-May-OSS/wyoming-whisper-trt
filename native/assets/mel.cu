
#define N_FFT 400
#define HALF 200
#define HOP 160
#define N_BINS 201

__device__ __forceinline__ unsigned key_of(float f) {
    unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float float_of(unsigned k) {
    unsigned u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    return __uint_as_float(u);
}

// tables: hann[N_FFT], then the DFT basis cos and sin, each [N_FFT][N_BINS]
// (cos/sin of 2*pi*k*n/N_FFT). filters: for mel m, weights[offset[m] ..
// offset[m] + count[m]) apply to bins start[m] .. start[m] + count[m]; spans
// holds offset, start, count per mel. Each block does FT frames, so every
// basis value read from L2 feeds FT frames, and the reads are coalesced.
#define FT 16
extern "C" __global__ void __launch_bounds__(256) mel_frames(
    const float* __restrict__ samples, int voiced, int n_active,
    const float* __restrict__ tables,
    const int* __restrict__ spans, const float* __restrict__ weights, int n_weights,
    int n_mels, float* __restrict__ logmel, int stride, unsigned* top)
{
    __shared__ float x[FT][N_FFT];
    __shared__ float power[FT][N_BINS];
    __shared__ unsigned block_top;
    extern __shared__ float w[];

    const int f0 = blockIdx.x * FT;
    const int t = threadIdx.x;
    const float* hann = tables;
    const float* cosb = tables + N_FFT;
    const float* sinb = cosb + N_FFT * N_BINS;
    if (t == 0) block_top = 0u;
    for (int i = t; i < FT * N_FFT; i += blockDim.x) {
        const int fi = i / N_FFT, n = i - fi * N_FFT;
        int j = (f0 + fi) * HOP - HALF + n;
        if (j < 0) j = -j;
        const float v = j < voiced ? samples[j] : 0.0f;
        x[fi][n] = v * hann[n];
    }
    for (int i = t; i < n_weights; i += blockDim.x) w[i] = weights[i];
    __syncthreads();

    for (int k = t; k < N_BINS; k += blockDim.x) {
        float re[FT], im[FT];
#pragma unroll
        for (int fi = 0; fi < FT; ++fi) { re[fi] = 0.0f; im[fi] = 0.0f; }
        for (int n = 0; n < N_FFT; ++n) {
            const float c = cosb[n * N_BINS + k], s = sinb[n * N_BINS + k];
#pragma unroll
            for (int fi = 0; fi < FT; ++fi) {
                re[fi] = fmaf(x[fi][n], c, re[fi]);
                im[fi] = fmaf(x[fi][n], s, im[fi]);
            }
        }
#pragma unroll
        for (int fi = 0; fi < FT; ++fi) power[fi][k] = re[fi] * re[fi] + im[fi] * im[fi];
    }
    __syncthreads();

    unsigned local = 0u;
    for (int i = t; i < FT * n_mels; i += blockDim.x) {
        const int fi = i / n_mels, m = i - fi * n_mels, f = f0 + fi;
        if (f >= n_active) continue;
        const int off = spans[3 * m], start = spans[3 * m + 1], count = spans[3 * m + 2];
        float acc = 0.0f;
        for (int q = 0; q < count; ++q) acc = fmaf(w[off + q], power[fi][start + q], acc);
        const float v = log10f(fmaxf(acc, 1e-10f));
        logmel[m * stride + f] = v;
        local = max(local, key_of(v));
    }
    atomicMax(&block_top, local);
    __syncthreads();
    if (t == 0) atomicMax(top, block_top);
}

__device__ __forceinline__ float finish(
    const float* logmel, int stride, int n_active, int n_out, const unsigned* top, int i)
{
    const float floor_ = log10f(1e-10f);
    const float hi = fmaxf(float_of(*top), floor_);
    const int m = i / n_out, f = i - m * n_out;
    const float v = f < n_active ? logmel[m * stride + f] : floor_;
    return (fmaxf(v, hi - 8.0f) + 4.0f) / 4.0f;
}

extern "C" __global__ void mel_finish_f32(
    const float* __restrict__ logmel, int stride, int n_active, int n_mels, int n_out,
    const unsigned* __restrict__ top, float* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_mels * n_out) out[i] = finish(logmel, stride, n_active, n_out, top, i);
}

extern "C" __global__ void mel_finish_f16(
    const float* __restrict__ logmel, int stride, int n_active, int n_mels, int n_out,
    const unsigned* __restrict__ top, unsigned short* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_mels * n_out) {
        unsigned short h;
        const float v = finish(logmel, stride, n_active, n_out, top, i);
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
        out[i] = h;
    }
}
