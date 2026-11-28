
extern "C" __global__
void fused_activation(
    const float* X,
    const float* bias,
    float* Y,
    const int rows,
    const int cols
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    int total = rows * cols;

    if (i < total) {

        int col = i % cols;

        float value = X[i] + bias[col];

        Y[i] = fmaxf(value, 0.0f);
    }
}
