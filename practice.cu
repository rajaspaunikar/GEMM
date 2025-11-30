#include<bits/stdc++.h>
#include<cuda_runtime.h>
using namespace std;
__global__
void checkThreadIndex(){
    printf("%d,%d,%d\n" , threadIdx.x , blockIdx.x , blockIdx.y);
}
int main(){
    dim3 blockDim(8);
    dim3 gridDim(2,2);
    checkThreadIndex<<<gridDim , blockDim>>>();
    cudaDeviceSynchronize();
}