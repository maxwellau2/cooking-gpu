# GPU Programming — Spot the Bug Exam

**Instructions:** Each question contains a CUDA code snippet with one or more bugs.
Identify what is wrong and explain how to fix it.

---

## Question 1 — Vector Addition Kernel

```cuda
__global__ void vectorAdd(float *A, float *B, float *C, int N) {
    int i = threadIdx.x;
    C[i] = A[i] + B[i];
}

int main() {
    int N = 100000;
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, N * sizeof(float));
    cudaMalloc(&d_B, N * sizeof(float));
    cudaMalloc(&d_C, N * sizeof(float));
    // ... copy data to device ...

    vectorAdd<<<1, N>>>(d_A, d_B, d_C, N);

    cudaMemcpy(h_C, d_C, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
}
```

**What is wrong with this kernel launch and indexing? How do you fix it?**

---

## Question 2 — Matrix Multiplication (Naive)

```cuda
__global__ void matMul(float *A, float *B, float *C, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    float sum = 0.0f;
    for (int k = 0; k < N; k++) {
        sum += A[row * N + k] * B[col * N + k];
    }
    C[row * N + col] = sum;
}
```

**What is wrong with the memory access pattern for matrix B? How do you fix it?**

---

## Question 3 — Shared Memory Reduction

```cuda
__global__ void reduceSum(float *input, float *output, int N) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < N) ? input[i] : 0.0f;

    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) {
            sdata[tid] += sdata[tid + s];
        }
    }

    if (tid == 0) output[blockIdx.x] = sdata[0];
}
```

**What critical synchronization primitive is missing? What happens without it?**

---

## Question 4 — Tiled Matrix Multiplication

```cuda
#define TILE_SIZE 16

__global__ void tiledMatMul(float *A, float *B, float *C, int N) {
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float sum = 0.0f;

    for (int t = 0; t < N / TILE_SIZE; t++) {
        tileA[threadIdx.y][threadIdx.x] = A[row * N + t * TILE_SIZE + threadIdx.x];
        tileB[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * N + col];

        for (int k = 0; k < TILE_SIZE; k++) {
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }
        __syncthreads();
    }
    C[row * N + col] = sum;
}
```

**There is a synchronization bug. Where is it and how do you fix it?**

---

## Question 5 — Async Memcpy with Streams

```cuda
float *h_data, *d_data;
cudaStream_t stream;

h_data = (float *)malloc(N * sizeof(float));
cudaStreamCreate(&stream);
cudaMalloc(&d_data, N * sizeof(float));

cudaMemcpyAsync(d_data, h_data, N * sizeof(float),
                cudaMemcpyHostToDevice, stream);

myKernel<<<grid, block, 0, stream>>>(d_data);
cudaStreamSynchronize(stream);
```

**What is wrong with the host memory allocation for async transfer? How do you fix it?**

---

## Question 6 — Race Condition in Histogram

```cuda
__global__ void histogram(int *data, int *bins, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        bins[data[i]] += 1;
    }
}
```

**What concurrency bug exists here? How do you fix it?**

---

## Question 7 — Warp Divergence

```cuda
__global__ void processData(float *data, float *output, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    if (i % 2 == 0) {
        output[i] = data[i] * 2.0f;
    } else {
        output[i] = data[i] + 1.0f;
    }
}
```

**This kernel suffers from warp divergence. Explain why and propose a fix.**

---

## Question 8 — Shared Memory Bank Conflicts

```cuda
__global__ void transpose(float *input, float *output, int width, int height) {
    __shared__ float tile[32][32];

    int xIdx = blockIdx.x * 32 + threadIdx.x;
    int yIdx = blockIdx.y * 32 + threadIdx.y;

    tile[threadIdx.y][threadIdx.x] = input[yIdx * width + xIdx];
    __syncthreads();

    int newX = blockIdx.y * 32 + threadIdx.x;
    int newY = blockIdx.x * 32 + threadIdx.y;
    output[newY * height + newX] = tile[threadIdx.x][threadIdx.y];
}
```

**This transpose kernel has bank conflicts on the shared memory read. How do you fix it?**

---

## Question 9 — cuBLAS Row-Major Mistake

```cuda
cublasHandle_t handle;
cublasCreate(&handle);

// A is MxK row-major, B is KxN row-major, C is MxN row-major
// Want to compute: C = A * B
cublasSgemm(handle,
    CUBLAS_OP_N, CUBLAS_OP_N,
    M, N, K,
    &alpha,
    d_A, M,     // lda
    d_B, K,     // ldb
    &beta,
    d_C, M);    // ldc
```

**cuBLAS assumes column-major layout. What is wrong and how do you fix it for row-major matrices?**

---

## Question 10 — Missing Bounds Check

```cuda
__global__ void scale(float *data, float factor, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    data[i] = data[i] * factor;
}

// Launch:
int threadsPerBlock = 256;
int blocks = (N + threadsPerBlock - 1) / threadsPerBlock;
scale<<<blocks, threadsPerBlock>>>(d_data, 2.0f, N);
```

**What happens when N is not a multiple of 256? How do you fix it?**

---

## Question 11 — Dynamic Shared Memory

```cuda
__global__ void dynamicShmem(float *input, float *output, int N) {
    extern __shared__ float sdata;
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < N) ? input[i] : 0.0f;
    __syncthreads();

    // ... use sdata ...
    output[i] = sdata[tid];
}

// Launch:
dynamicShmem<<<grid, block>>>(d_in, d_out, N);
```

**There are two bugs related to dynamic shared memory. Find them.**

---

## Question 12 — cudaMemcpy Direction Error

```cuda
float *h_A = (float *)malloc(N * sizeof(float));
float *d_A;
cudaMalloc(&d_A, N * sizeof(float));

// Initialize h_A on host...
for (int i = 0; i < N; i++) h_A[i] = i;

// Copy to device
cudaMemcpy(h_A, d_A, N * sizeof(float), cudaMemcpyHostToDevice);

// Launch kernel
myKernel<<<grid, block>>>(d_A);

// Copy results back
cudaMemcpy(d_A, h_A, N * sizeof(float), cudaMemcpyDeviceToHost);
```

**What is wrong with the cudaMemcpy calls? How do you fix them?**

---

## Question 13 — Warp Shuffle Reduction

```cuda
__global__ void warpReduceSum(float *input, float *output, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float val = (i < N) ? input[i] : 0.0f;

    // Warp-level reduction
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }

    // Every thread writes the result
    if (threadIdx.x == 0) {
        output[blockIdx.x] = val;
    }
}
```

**This kernel only reduces within a single warp. What is missing for a block with more than 32 threads?**

---

## Question 14 — Memory Coalescing (AoS vs SoA)

```cuda
struct Particle {
    float x, y, z;
    float vx, vy, vz;
    float mass;
};

__global__ void updatePositions(Particle *particles, float dt, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    particles[i].x += particles[i].vx * dt;
    particles[i].y += particles[i].vy * dt;
    particles[i].z += particles[i].vz * dt;
}
```

**This kernel has poor memory coalescing. Explain why and propose a better data layout.**

---

## Question 15 — Error Handling

```cuda
cudaMalloc(&d_A, N * sizeof(float));
cudaMemcpy(d_A, h_A, N * sizeof(float), cudaMemcpyHostToDevice);
myKernel<<<grid, block>>>(d_A, N);
cudaMemcpy(h_A, d_A, N * sizeof(float), cudaMemcpyDeviceToHost);

printf("Result: %f\n", h_A[0]);
```

**This code has no error handling. What could silently go wrong, and how do you add proper error checking?**

---

## Question 16 — Occupancy Killer

```cuda
__global__ void heavyKernel(float *input, float *output, int N) {
    float r0, r1, r2, r3, r4, r5, r6, r7;
    float r8, r9, r10, r11, r12, r13, r14, r15;
    float r16, r17, r18, r19, r20, r21, r22, r23;
    float r24, r25, r26, r27, r28, r29, r30, r31;
    float r32, r33, r34, r35, r36, r37, r38, r39;
    float r40, r41, r42, r43, r44, r45, r46, r47;
    float r48, r49, r50, r51, r52, r53, r54, r55;
    float r56, r57, r58, r59, r60, r61, r62, r63;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // ... lots of computation using all 64 registers ...
    r0 = input[i];
    // ... chain of dependent computations ...
    output[i] = r0 + r63;
}

// Launch with 1024 threads per block
heavyKernel<<<N/1024, 1024>>>(d_in, d_out, N);
```

**Why will this kernel have poor occupancy? What are two ways to improve it?**

---

## Question 17 — Stream Overlap Failure

```cuda
cudaStream_t s1, s2;
cudaStreamCreate(&s1);
cudaStreamCreate(&s2);

// Attempt to overlap two kernels
cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);  // default stream
kernelA<<<grid, block, 0, s1>>>(d_A);

cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);  // default stream
kernelB<<<grid, block, 0, s2>>>(d_B);

cudaDeviceSynchronize();
```

**Why won't kernelA and kernelB overlap? How do you fix it?**

---

## Question 18 — Sparse Matrix Format Bug

```cuda
// CSR representation of a 4x4 matrix:
// [1 0 2 0]
// [0 3 0 0]
// [4 0 5 6]
// [0 0 0 7]

int rowPtr[]    = {0, 2, 3, 6, 7};
int colIdx[]    = {0, 2, 1, 0, 2, 3, 3};
float values[]  = {1, 2, 3, 4, 5, 6, 7};

// To access element (2, 3):
float getElement(int row, int col) {
    for (int j = rowPtr[row]; j < rowPtr[row]; j++) {
        if (colIdx[j] == col) return values[j];
    }
    return 0.0f;
}
```

**There is a bug in the `getElement` function. Find it.**

---

## Question 19 — Conjugate Gradient Missing Step

```cuda
// Conjugate Gradient iteration (simplified pseudocode on GPU):
// Given: A (SPD matrix), b (RHS), x0 (initial guess)

r = b - A * x;           // initial residual
p = r;                    // initial search direction
rsold = dot(r, r);

for (int i = 0; i < maxIter; i++) {
    Ap = A * p;                         // SpMV
    alpha = rsold / dot(p, Ap);
    x = x + alpha * p;                  // update solution
    r = r - alpha * Ap;                 // update residual
    rsnew = dot(r, r);
    if (sqrt(rsnew) < tol) break;

    p = r;                              // update search direction
    rsold = rsnew;
}
```

**The search direction update is wrong. What is the correct formula?**

---

## Question 20 — Gauss-Seidel Parallelization

```cuda
__global__ void gaussSeidel2D(float *u, float *f, float h2, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i < N-1 && j < N-1) {
        u[i * N + j] = 0.25f * (u[(i-1)*N + j] + u[(i+1)*N + j]
                               + u[i*N + (j-1)] + u[i*N + (j+1)]
                               - h2 * f[i*N + j]);
    }
}
```

**Why is this a fundamentally flawed parallel implementation of Gauss-Seidel? What alternative iterative method is better suited for GPU parallelization?**

---

*End of Exam — 20 Questions*
