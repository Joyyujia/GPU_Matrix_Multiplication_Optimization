// ;-*- mode: c;-*-
// Matrix multiply device code
#include <assert.h>
#include <math.h>
#include "../src/utils.h"
#include "../src/types.h"
#include "mytypes.h"
using namespace std;

#include <stdio.h>

#ifdef NAIVE
__global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B) {

    int I =  blockIdx.y*blockDim.y + threadIdx.y;
    int J =  blockIdx.x*blockDim.x + threadIdx.x;

    if((I < N) && (J < N)){
        _FTYPE_ _c = 0;
        for (unsigned int k = 0; k < N; k++) {
            _FTYPE_ a = A[I * N + k];
            _FTYPE_ b = B[k * N + J];
            _c += a * b;
        }
        C[I * N + J] = _c;
    }
}

#elif Tiling1d
//1D Tiling: 4 outputs per thread for better register utilization
#define TILE_WIDTH 16
#define TILE_Y 4  // Each thread computes 4 output elements

__global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B) {

    // Dynamic shared memory for tiles of A and B
    // A_tile: (TILE_WIDTH * TILE_Y) x TILE_WIDTH = 64 x 16
    // B_tile: TILE_WIDTH x TILE_WIDTH = 16 x 16
    extern __shared__ _FTYPE_ shared_mem[];
    _FTYPE_ *A_tile = shared_mem;
    _FTYPE_ *B_tile = shared_mem + (TILE_WIDTH * TILE_Y) * TILE_WIDTH;

    // Thread indices within the block
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Each thread computes TILE_Y (4) output elements vertically
    // With stride of (blockDim.y) between them
    int col = blockIdx.x * TILE_WIDTH + tx;

    // Register array to accumulate 4 output values
    _FTYPE_ Csub[TILE_Y] = {0, 0, 0, 0};

    // Loop over tiles in the K dimension
    int numTiles = (N + TILE_WIDTH - 1) / TILE_WIDTH;
    
    for (int t = 0; t < numTiles; t++) {
        int A_col = t * TILE_WIDTH + tx;
        
        // Each thread loads TILE_Y (4) elements from A into shared memory
        // Load at positions: ty, ty+blockDim.y, ty+2*blockDim.y, ty+3*blockDim.y
        #pragma unroll
        for (int i = 0; i < TILE_Y; i++) {
            int row = blockIdx.y * (TILE_WIDTH * TILE_Y) + ty + i * blockDim.y;
            if (row < N && A_col < N) {
                A_tile[(ty + i * blockDim.y) * TILE_WIDTH + tx] = A[row * N + A_col];
            } else {
                A_tile[(ty + i * blockDim.y) * TILE_WIDTH + tx] = 0;
            }
        }

        // Each thread loads 1 element from B into shared memory (standard 16x16 tile)
        int B_row = t * TILE_WIDTH + ty;
        if (B_row < N && col < N) {
            B_tile[ty * TILE_WIDTH + tx] = B[B_row * N + col];
        } else {
            B_tile[ty * TILE_WIDTH + tx] = 0;
        }

        // Synchronize to ensure tiles are loaded
        __syncthreads();

        // Compute partial dot products for TILE_Y outputs
        #pragma unroll
        for (int k = 0; k < TILE_WIDTH; k++) {
            _FTYPE_ b_val = B_tile[k * TILE_WIDTH + tx];
            #pragma unroll
            for (int i = 0; i < TILE_Y; i++) {
                Csub[i] += A_tile[(ty + i * blockDim.y) * TILE_WIDTH + k] * b_val;
            }
        }

        // Synchronize before loading next tile
        __syncthreads();
    }

    // Write TILE_Y results to global memory
    #pragma unroll
    for (int i = 0; i < TILE_Y; i++) {
        int row = blockIdx.y * (TILE_WIDTH * TILE_Y) + ty + i * blockDim.y;
        if (row < N && col < N) {
            C[row * N + col] = Csub[i];
        }
    }
}
#else
//2D Tiling: 4*4 output per thread with COALESCED memory access
#define TILE_WIDTH TILEDIM_K
#define OUT_SIZE_M TILESCALE_M 
#define OUT_SIZE_N TILESCALE_N
// Each thread computes 4*4 output for C

__global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B) {

    // Dynamic shared memory for tiles of A and B
    // A_tile: TILEDIM_M x TILE_WIDTH
    // B_tile: TILE_WIDTH x TILEDIM_N
    // Added Pipelining
    extern __shared__ _FTYPE_ shared_mem[];
    _FTYPE_ *A_tile0 = shared_mem;
    _FTYPE_ *B_tile0 = A_tile0 + TILEDIM_M * TILE_WIDTH;
    _FTYPE_ *A_tile1 = B_tile0 + TILE_WIDTH * TILEDIM_N;
    _FTYPE_ *B_tile1 = A_tile1 + TILEDIM_M * TILE_WIDTH;

    auto Acur = A_tile0; 
    auto Bcur = B_tile0;   
    auto Anxt = A_tile1; 
    auto Bnxt = B_tile1;

    // Thread indices within the block
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Start location of C covered by current block
    // CHANGED: Reorganize so each thread's 4 elements are strided, not consecutive
    // This allows adjacent tx threads to access consecutive columns for coalescing
    int row_start = blockIdx.y * TILEDIM_M + ty * OUT_SIZE_M;
    int col_start = blockIdx.x * TILEDIM_N + tx;  // Changed from tx * OUT_SIZE

    // Register 2d array to accumulate 4*4 output values for C
    _FTYPE_ Csub[OUT_SIZE_M][OUT_SIZE_N] = {0};

    int numTiles = (N + TILE_WIDTH - 1) / TILE_WIDTH;
    //First stage load
    int t = 0;
    // Load A tile: need to load TILE_WIDTH columns with blockDim.x threads
    #pragma unroll
    for (int col_offset = 0; col_offset < TILE_WIDTH; col_offset += blockDim.x) {
        int A_col = t * TILE_WIDTH + tx + col_offset;
        #pragma unroll
        for (int i = 0; i < OUT_SIZE_M; i++) {
            int A_row = row_start + i;

            if (A_row < N && A_col < N) {
                Acur[(ty * OUT_SIZE_M + i) * TILE_WIDTH + tx + col_offset] = A[A_row * N + A_col];
            } else {
                Acur[(ty * OUT_SIZE_M + i) * TILE_WIDTH + tx + col_offset] = 0;
            }
        }
    }

    // Load B tile: need to load TILE_WIDTH rows with blockDim.y threads
    #pragma unroll
    for (int row_offset = 0; row_offset < TILE_WIDTH; row_offset += blockDim.y) {
        int B_row = t * TILE_WIDTH + ty + row_offset;
        #pragma unroll
        for (int j = 0; j < OUT_SIZE_N; j++){
            // CHANGED: j*blockDim.x + tx instead of tx*OUT_SIZE + j
            // Now adjacent tx threads access consecutive columns!
            int B_col = blockIdx.x * TILEDIM_N + j * blockDim.x + tx;

            if (B_row < N && B_col < N) {
                // CHANGED: Adjust shared memory layout to match new access pattern
                Bcur[(ty + row_offset) * TILEDIM_N + j * blockDim.x + tx] = B[B_row * N + B_col];
            } else {
                Bcur[(ty + row_offset) * TILEDIM_N + j * blockDim.x + tx] = 0;
            }
        }
    }
    __syncthreads();

    // For 1 to numTiles-1 stages
    // Do compute and load for next stage.
    for (int t = 0; t < numTiles; t++) {
        // Compute
        // Multiply A_tile by B_tile (64*16 and 16*64) to update 4*4 Csub 
        #pragma unroll
        for (int k = 0; k < TILE_WIDTH; k++) {
            // 4*1 vector from A_tile
            _FTYPE_ aReg[OUT_SIZE_M];
            #pragma unroll
            for (int i = 0; i < OUT_SIZE_M; i++){
                aReg[i] = Acur[(ty * OUT_SIZE_M + i) * TILE_WIDTH + k];
            }
            // 1*4 vector from B_tile - CHANGED indexing to match new layout
            _FTYPE_ bReg[OUT_SIZE_N];
            #pragma unroll
            for (int j = 0; j < OUT_SIZE_N; j++){
                bReg[j] = Bcur[k * TILEDIM_N + j * blockDim.x + tx];
            }
            
            // accumlate for 4*4 tile in C
            #pragma unroll
            for (int i = 0; i< OUT_SIZE_M; i++){
                #pragma unroll
                for (int j = 0; j <OUT_SIZE_N; j++){
                    Csub[i][j] += aReg[i] * bReg[j];
                }
            }
        }
        
        //Load
        // No load for last stage
        if (t + 1 < numTiles) {
            //__syncthreads();
            // COALESCED: Adjacent tx threads access consecutive columns
            int tn = t+1;
            
            // Load A tile: need to load TILE_WIDTH columns with blockDim.x threads
            #pragma unroll
            for (int col_offset = 0; col_offset < TILE_WIDTH; col_offset += blockDim.x) {
                int A_col = tn * TILE_WIDTH + tx + col_offset;
                
                // Each thread loads four rows from A into shared memory
                // This is already coalesced - adjacent tx access consecutive columns
                #pragma unroll
                for (int i = 0; i < OUT_SIZE_M; i++) {
                    int A_row = row_start + i;

                    if (A_row < N && A_col < N) {
                        Anxt[(ty * OUT_SIZE_M + i) * TILE_WIDTH + tx + col_offset] = A[A_row * N + A_col];
                    } else {
                        Anxt[(ty * OUT_SIZE_M + i) * TILE_WIDTH + tx + col_offset] = 0;
                    }
                }
            }

            // COALESCED: Reorganize B loading so adjacent tx access consecutive columns
            // Load TILE_WIDTH rows with blockDim.y threads
            #pragma unroll
            for (int row_offset = 0; row_offset < TILE_WIDTH; row_offset += blockDim.y) {
                int B_row = tn * TILE_WIDTH + ty + row_offset;
                #pragma unroll
                for (int j = 0; j < OUT_SIZE_N; j++){
                    // CHANGED: j*blockDim.x + tx instead of tx*OUT_SIZE + j
                    // Now adjacent tx threads access consecutive columns!
                    int B_col = blockIdx.x * TILEDIM_N + j * blockDim.x + tx;

                    if (B_row < N && B_col < N) {
                        // CHANGED: Adjust shared memory layout to match new access pattern
                        Bnxt[(ty + row_offset) * TILEDIM_N + j * blockDim.x + tx] = B[B_row * N + B_col];
                    } else {
                        Bnxt[(ty + row_offset) * TILEDIM_N + j * blockDim.x + tx] = 0;
                    }
                }
            }
            
            __syncthreads();
            // Swap 
            _FTYPE_* tmpA = Acur; 
            Acur = Anxt; 
            Anxt = tmpA;
            _FTYPE_* tmpB = Bcur; 
            Bcur = Bnxt; 
            Bnxt = tmpB;
        }
    }

    // Write results to global memory - CHANGED to match new column layout
    #pragma unroll
    for (int i = 0; i < OUT_SIZE_M; i++) {
        int row = row_start + i;
        #pragma unroll
        for (int j = 0; j < OUT_SIZE_N; j++){
            // CHANGED: columns are now strided by blockDim.x instead of consecutive
            int col = col_start + j * blockDim.x;
            if (row < N && col < N) {
                C[row * N + col] = Csub[i][j];
            }
        }
    }
}
#endif
