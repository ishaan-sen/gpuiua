#include <cuda_runtime.h>
#include <iostream>

// Override default allocator to use managed memory
extern "C" void* malloc(size_t size) {
    void* ptr;
    cudaMallocManaged(&ptr, size);
    return ptr;
}

extern "C" void free(void* ptr) {
    cudaFree(ptr);
}

extern "C" int32_t f();

int main() {
    cudaSetDevice(0);
    int32_t result = f();
    cudaDeviceSynchronize();
    std::cout << "Result: " << result << std::endl;
    return 0;
}
