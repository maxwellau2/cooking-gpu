# GPU Programming — Spot the Bug Exam — ANSWER KEY

---

## Answer 1 — Vector Addition Kernel

**Bugs:**
1. **Index calculation uses only `threadIdx.x`**, ignoring `blockIdx.x`. This means only threads within a single block compute indices, so at most 1024 elements are processed.
2. **Launch config `<<<1, N>>>` with N=100,000** exceeds the max threads per block (1024). This will fail silently.

**Fix:**
```cuda
__global__ void vectorAdd(float *A, float *B, float *C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // global index
    if (i < N)
        C[i] = A[i] + B[i];
}

// Launch:
int threadsPerBlock = 256;
int blocks = (N + threadsPerBlock - 1) / threadsPerBlock;
vectorAdd<<<blocks, threadsPerBlock>>>(d_A, d_B, d_C, N);
```

---

## Answer 2 — Matrix Multiplication (Naive)

**Bug:** Matrix B is accessed as `B[col * N + k]` — this traverses B column-by-column, which means consecutive threads (varying `col`) access memory with stride N. This is **non-coalesced** and wastes bandwidth.

The correct access for B in row-major layout is `B[k * N + col]` (row k, column col).

**Fix:**
```cuda
sum += A[row * N + k] * B[k * N + col];  // coalesced: consecutive threads read consecutive cols
```

---

## Answer 3 — Shared Memory Reduction

**Bug:** Missing `__syncthreads()` inside the reduction loop. Without it, threads may read `sdata[tid + s]` before another thread has finished writing to that location in a previous iteration.

**Fix:**
```cuda
for (int s = 1; s < blockDim.x; s *= 2) {
    __syncthreads();  // ADD THIS — ensure all writes from previous iteration are visible
    if (tid % (2 * s) == 0) {
        sdata[tid] += sdata[tid + s];
    }
}
```

Also, a `__syncthreads()` after the initial load of `sdata[tid]` is needed (before the loop begins) to ensure all threads have loaded their data.

---

## Answer 4 — Tiled Matrix Multiplication

**Bug:** The `__syncthreads()` is placed **after** the inner computation loop but **not before** it. This means threads may start reading from `tileA`/`tileB` before all threads have finished loading data into shared memory. Additionally, there is no `__syncthreads()` at the end of each tile iteration to prevent a thread from overwriting a tile while another thread is still reading from it.

**Fix:** Two `__syncthreads()` calls are needed per tile iteration:
```cuda
for (int t = 0; t < N / TILE_SIZE; t++) {
    tileA[threadIdx.y][threadIdx.x] = A[row * N + t * TILE_SIZE + threadIdx.x];
    tileB[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * N + col];
    __syncthreads();  // 1) ensure all data is loaded before computation

    for (int k = 0; k < TILE_SIZE; k++) {
        sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
    }
    __syncthreads();  // 2) ensure all computation is done before next tile overwrites
}
```

---

## Answer 5 — Async Memcpy with Streams

**Bug:** `h_data` is allocated with `malloc()` (pageable memory). `cudaMemcpyAsync` requires **pinned (page-locked) host memory** to perform true asynchronous DMA transfers. With pageable memory, the transfer silently falls back to synchronous behavior, defeating the purpose of streams.

**Fix:**
```cuda
cudaMallocHost(&h_data, N * sizeof(float));  // pinned memory
// OR
cudaHostAlloc(&h_data, N * sizeof(float), cudaHostAllocDefault);
```
Remember to free with `cudaFreeHost(h_data)` instead of `free()`.

---

## Answer 6 — Race Condition in Histogram

**Bug:** Multiple threads may read, increment, and write `bins[data[i]]` simultaneously when different threads have the same `data[i]` value. This is a classic **read-modify-write race condition** — updates are lost.

**Fix:** Use atomic operations:
```cuda
atomicAdd(&bins[data[i]], 1);
```

For better performance, use shared memory for per-block partial histograms, then atomically merge into global memory.

---

## Answer 7 — Warp Divergence

**Bug:** Within each warp of 32 consecutive threads, even-indexed and odd-indexed threads take different branches. This causes **warp divergence** — the warp must execute both paths serially, with half the threads idle during each path. Every warp is affected since the branching alternates every thread.

**Fix:** Reorganize so that entire warps take the same branch. For example, split into two separate kernel calls or restructure the data so that even elements are in the first half and odd elements in the second half:
```cuda
// Process even and odd elements in separate contiguous blocks
// so threads within a warp all take the same branch
int half = N / 2;
if (i < half) {
    int idx = i * 2;       // even indices
    output[idx] = data[idx] * 2.0f;
} else {
    int idx = (i - half) * 2 + 1;  // odd indices
    output[idx] = data[idx] + 1.0f;
}
```

---

## Answer 8 — Shared Memory Bank Conflicts

**Bug:** When reading from shared memory for the transposed write, the access `tile[threadIdx.x][threadIdx.y]` causes **bank conflicts**. Consecutive threads (varying `threadIdx.x`) access column elements of the tile, which all map to the **same bank** (32 banks, stride of 32 elements = same bank). This creates 32-way bank conflicts.

**Fix:** Add padding to the shared memory declaration:
```cuda
__shared__ float tile[32][32 + 1];  // +1 padding breaks the stride alignment
```

The extra column shifts each row by one element, so consecutive threads accessing a column now hit different banks.

---

## Answer 9 — cuBLAS Row-Major Mistake

**Bug:** cuBLAS assumes **column-major** layout. Passing row-major data with `CUBLAS_OP_N` and leading dimensions M, K, M produces incorrect results. The leading dimensions are wrong — for column-major, `lda` should be the number of rows.

**Fix:** Use the transpose trick. A row-major matrix is equivalent to the transpose of a column-major matrix. Compute `C = A * B` in row-major by computing `C^T = B^T * A^T` in column-major:
```cuda
cublasSgemm(handle,
    CUBLAS_OP_N, CUBLAS_OP_N,
    N, M, K,          // swapped M and N
    &alpha,
    d_B, N,            // B^T in col-major, ldb = N
    d_A, K,            // A^T in col-major, lda = K
    &beta,
    d_C, N);           // C^T in col-major, ldc = N
```

---

## Answer 10 — Missing Bounds Check

**Bug:** When `N` is not a multiple of 256, the grid launches `ceil(N/256)` blocks, meaning the last block has threads with `i >= N`. These threads access `data[i]` **out of bounds**, causing undefined behavior (crashes, data corruption, or silent errors).

**Fix:** Add a bounds check:
```cuda
__global__ void scale(float *data, float factor, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {                    // ADD bounds check
        data[i] = data[i] * factor;
    }
}
```

---

## Answer 11 — Dynamic Shared Memory

**Bugs:**
1. `extern __shared__ float sdata;` should be an **array**: `extern __shared__ float sdata[];` — without `[]`, it declares a single float, not a dynamically-sized array.
2. The kernel launch `dynamicShmem<<<grid, block>>>(...)` does not specify the shared memory size. It should be: `dynamicShmem<<<grid, block, blockDim * sizeof(float)>>>(...)` to allocate the dynamic shared memory.

**Fix:**
```cuda
extern __shared__ float sdata[];  // array declaration

// Launch with shared memory size:
dynamicShmem<<<grid, block, block.x * sizeof(float)>>>(d_in, d_out, N);
```

---

## Answer 12 — cudaMemcpy Direction Error

**Bug:** The `cudaMemcpy` arguments are **reversed** in both calls. `cudaMemcpy(dst, src, ...)`:
- First call: `cudaMemcpy(h_A, d_A, ..., cudaMemcpyHostToDevice)` — dst is host, src is device, but direction says HostToDevice. The pointers are swapped.
- Second call: Same issue in reverse.

**Fix:**
```cuda
// Copy host → device: dst=d_A, src=h_A
cudaMemcpy(d_A, h_A, N * sizeof(float), cudaMemcpyHostToDevice);

// Copy device → host: dst=h_A, src=d_A
cudaMemcpy(h_A, d_A, N * sizeof(float), cudaMemcpyDeviceToHost);
```

---

## Answer 13 — Warp Shuffle Reduction

**Bug:** The shuffle reduction only reduces within a single warp (32 threads). If the block has more than 32 threads (e.g., 256), each warp reduces independently but the results across warps are **never combined**.

**Fix:** Use a two-level reduction:
1. Each warp reduces to its lane 0 using `__shfl_down_sync`.
2. Warp-0 lane values are written to shared memory.
3. A final warp-level reduction combines the per-warp results.

```cuda
__shared__ float warpSums[32];  // max 32 warps per block

// After warp reduction:
int warpId = threadIdx.x / 32;
int lane = threadIdx.x % 32;
if (lane == 0) warpSums[warpId] = val;
__syncthreads();

// Final reduction by first warp
if (warpId == 0) {
    val = (lane < blockDim.x / 32) ? warpSums[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    if (lane == 0) output[blockIdx.x] = val;
}
```

---

## Answer 14 — Memory Coalescing (AoS vs SoA)

**Bug:** The `Particle` struct uses **Array of Structures (AoS)** layout. When thread `i` accesses `particles[i].x`, consecutive threads access memory locations that are `sizeof(Particle)` = 28 bytes apart. This means non-coalesced access — a single memory transaction cannot serve consecutive threads.

**Fix:** Use **Structure of Arrays (SoA)**:
```cuda
struct Particles {
    float *x, *y, *z;
    float *vx, *vy, *vz;
    float *mass;
};

__global__ void updatePositions(Particles p, float dt, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    p.x[i] += p.vx[i] * dt;  // consecutive threads access consecutive floats — coalesced
    p.y[i] += p.vy[i] * dt;
    p.z[i] += p.vz[i] * dt;
}
```

---

## Answer 15 — Error Handling

**Bug:** No CUDA API return values are checked. Any of `cudaMalloc`, `cudaMemcpy`, or the kernel launch could fail silently (e.g., out-of-memory, invalid arguments, kernel errors). The program would print garbage or zero and give no indication of failure.

**Fix:** Check every CUDA call:
```cuda
#define CUDA_CHECK(call) do {                                    \
    cudaError_t err = call;                                      \
    if (err != cudaSuccess) {                                    \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",            \
                __FILE__, __LINE__, cudaGetErrorString(err));    \
        exit(EXIT_FAILURE);                                      \
    }                                                            \
} while(0)

CUDA_CHECK(cudaMalloc(&d_A, N * sizeof(float)));
CUDA_CHECK(cudaMemcpy(d_A, h_A, N * sizeof(float), cudaMemcpyHostToDevice));
myKernel<<<grid, block>>>(d_A, N);
CUDA_CHECK(cudaGetLastError());        // check launch errors
CUDA_CHECK(cudaDeviceSynchronize());   // check execution errors
CUDA_CHECK(cudaMemcpy(h_A, d_A, N * sizeof(float), cudaMemcpyDeviceToHost));
```

---

## Answer 16 — Occupancy Killer

**Bug:** The kernel declares 64 `float` variables (= 64 registers). With 1024 threads per block, each SM needs 1024 × 64 = 65,536 registers. Most GPUs have 65,536 registers per SM, so only **one block** can run per SM. This gives very low occupancy, meaning the GPU cannot hide memory latency by switching between warps from different blocks.

**Two ways to improve:**
1. **Reduce threads per block** (e.g., 256) so multiple blocks can share the SM's register file.
2. **Reduce register usage** by refactoring the computation to reuse fewer variables, using `__launch_bounds__` to hint the compiler, or letting values spill to local memory (trade-off: spilling is slow but increases occupancy).

---

## Answer 17 — Stream Overlap Failure

**Bug:** The `cudaMemcpy` calls (without `Async`) use the **default stream (stream 0)**. The default stream implicitly synchronizes with all other streams — it acts as a barrier. So `kernelA` on `s1` cannot start until the first `cudaMemcpy` completes, and the second `cudaMemcpy` waits for `kernelA` to finish. No overlap occurs.

**Fix:** Use `cudaMemcpyAsync` with the corresponding streams:
```cuda
cudaMemcpyAsync(d_A, h_A, size, cudaMemcpyHostToDevice, s1);
kernelA<<<grid, block, 0, s1>>>(d_A);

cudaMemcpyAsync(d_B, h_B, size, cudaMemcpyHostToDevice, s2);
kernelB<<<grid, block, 0, s2>>>(d_B);
```
Also ensure `h_A` and `h_B` are **pinned memory** (allocated with `cudaMallocHost`).

---

## Answer 18 — Sparse Matrix Format Bug

**Bug:** The loop condition is `j < rowPtr[row]` — it should be `j < rowPtr[row + 1]`. As written, the loop compares `j` to the same value it was initialized to (`rowPtr[row]`), so the loop body **never executes** and the function always returns 0.

**Fix:**
```cuda
for (int j = rowPtr[row]; j < rowPtr[row + 1]; j++) {
    if (colIdx[j] == col) return values[j];
}
```

---

## Answer 19 — Conjugate Gradient Missing Step

**Bug:** The search direction update `p = r` is wrong. It should incorporate the previous search direction scaled by beta to maintain **A-conjugacy** of the search directions.

**Fix:**
```cuda
beta = rsnew / rsold;
p = r + beta * p;    // correct CG search direction update
```

Without beta, the algorithm degenerates into steepest descent, which has much slower convergence.

---

## Answer 20 — Gauss-Seidel Parallelization

**Bug:** Gauss-Seidel has an inherent **sequential data dependency**: the update of `u[i,j]` uses the **already-updated** values of `u[i-1,j]` and `u[i,j-1]` from the current iteration. When run in parallel, there is no guarantee that neighbors have been updated — threads race and the result depends on execution order. This violates the fundamental requirement of the Gauss-Seidel method.

**Better alternative:** **Jacobi iteration** is naturally parallel. It reads from the old array and writes to a new array, so there are no data dependencies between thread updates:
```cuda
u_new[i*N+j] = 0.25f * (u_old[(i-1)*N+j] + u_old[(i+1)*N+j]
                       + u_old[i*N+(j-1)] + u_old[i*N+(j+1)]
                       - h2 * f[i*N+j]);
```
Swap `u_old` and `u_new` pointers between iterations.

Another option is **Red-Black Gauss-Seidel**, which colors grid points in a checkerboard pattern and updates all "red" points first (no dependencies among themselves), then all "black" points. This provides some parallelism while preserving Gauss-Seidel's faster convergence.

---

*End of Answer Key*
