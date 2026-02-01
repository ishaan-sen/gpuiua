#include <stdio.h>
#include <cuda.h>

extern "C" int f();

int main() {
    // Initialize CUDA before calling any MLIR-generated code
    CUresult err = cuInit(0);
    if (err != CUDA_SUCCESS) {
        const char *errStr;
        cuGetErrorString(err, &errStr);
        fprintf(stderr, "CUDA initialization failed: %s\n", errStr);
        return 1;
    }
    
    // Create a CUDA context (required for CUDA operations)
    CUdevice device;
    CUcontext context;
    
    err = cuDeviceGet(&device, 0);
    if (err != CUDA_SUCCESS) {
        const char *errStr;
        cuGetErrorString(err, &errStr);
        fprintf(stderr, "Failed to get CUDA device: %s\n", errStr);
        return 1;
    }
    
    err = cuCtxCreate(&context, 0, device);
    if (err != CUDA_SUCCESS) {
        const char *errStr;
        cuGetErrorString(err, &errStr);
        fprintf(stderr, "Failed to create CUDA context: %s\n", errStr);
        return 1;
    }
    
    // Now call the MLIR-generated function
    int result = f();
    printf("Result: %d\n", result);
    printf("Expected: 2470\n");
    
    // Cleanup
    cuCtxDestroy(context);
    
    return 0;
}
