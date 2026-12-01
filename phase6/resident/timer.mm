#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <torch/mps.h>
// Capture the actual underlying buffer. MPS may commit-and-continue its wrapper during GEMMs.
extern "C" void* command6(){
    id<MTLCommandBuffer> cb=torch::mps::get_command_buffer();
    if([cb isKindOfClass:[MPSCommandBuffer class]]) cb=((MPSCommandBuffer*)cb).rootCommandBuffer;
    return (__bridge_retained void*)cb;
}
extern "C" double span6(void* first,void* last){
    id<MTLCommandBuffer> a=(__bridge_transfer id<MTLCommandBuffer>)first;
    id<MTLCommandBuffer> b=(__bridge_transfer id<MTLCommandBuffer>)last;
    if(a.status!=MTLCommandBufferStatusCompleted || b.status!=MTLCommandBufferStatusCompleted)return -1;
    return (b.GPUEndTime-a.GPUStartTime)*1e6;
}
