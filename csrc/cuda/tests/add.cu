extern "C" __global__ void add_one(int *data) {
    data[threadIdx.x] += 1;
}
