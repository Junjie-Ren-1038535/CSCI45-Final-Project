
#define TILE_SIZE 16

extern "C" __global__
void matmul_tiled(
    const float* A,
    const float* B,
    float* C,
    const int N
) {
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;

    float sum = 0.0f;

    int numTiles = (N + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < numTiles; t++) {

        int aCol = t * TILE_SIZE + tx;
        int bRow = t * TILE_SIZE + ty;

        if (row < N && aCol < N) {
            tileA[ty][tx] = A[row * N + aCol];
        } else {
            tileA[ty][tx] = 0.0f;
        }

        if (bRow < N && col < N) {
            tileB[ty][tx] = B[bRow * N + col];
        } else {
            tileB[ty][tx] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {

            sum += tileA[ty][k]
                 * tileB[k][tx];

        }

        __syncthreads();
    }

    if (row < N && col < N) {

        C[row * N + col] = sum;

    }
}
