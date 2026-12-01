#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstring>
#include <string>
#include <chrono>

// Synchronous boundary for the research harness. Inputs stay resident between launches.
struct Context {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    NSMutableDictionary *pipelines;
    NSMutableDictionary *buffers;
    int next = 1;
};
struct Step {
    char name[64];
    int ids[20];
    int count, groups_x, groups_y, threads;
    unsigned args[8];
};
static thread_local std::string failure;
extern "C" const char* rl_error() { return failure.c_str(); }
extern "C" void* rl_open(const char* shader) {
    @autoreleasepool {
        Context* c=new Context();
        c->device=MTLCreateSystemDefaultDevice();
        if (!c->device) {failure="No Metal GPU";delete c;return nullptr;}
        c->queue=[c->device newCommandQueue];
        MTLCompileOptions* o=[MTLCompileOptions new];
        o.mathMode=MTLMathModeSafe;
        o.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        NSError* e=nil;
        c->library=[c->device newLibraryWithSource:[NSString stringWithUTF8String:shader] options:o error:&e];
        if (!c->library) {failure=e.localizedDescription.UTF8String;delete c;return nullptr;}
        c->buffers=[NSMutableDictionary new];c->pipelines=[NSMutableDictionary new];
        return c;
    }
}
extern "C" const char* rl_info(Context* c){
    static thread_local std::string information;
    NSMutableArray *sets=[NSMutableArray new]; for (id<MTLCounterSet> s in c->device.counterSets) [sets addObject:s.name];
    information=[NSString stringWithFormat:@"%@ | counter sets: %@",c->device.name,[sets componentsJoinedByString:@", "]].UTF8String;return information.c_str();
}
extern "C" void rl_close(Context* c) {delete c;}
extern "C" int rl_buffer(Context* c, size_t size, const void* bytes) {
    @autoreleasepool {
        size_t requested=size;size=std::max(size,size_t(4));
        id<MTLBuffer> b=[c->device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b){failure="Metal allocation failed";return -1;}
        if (bytes) std::memcpy(b.contents,bytes,requested); else std::memset(b.contents,0,size);
        int i=c->next++;c->buffers[@(i)]=b;return i;
    }
}
extern "C" void rl_free(Context* c,int i){[c->buffers removeObjectForKey:@(i)];}
extern "C" int rl_copy(Context* c,int i,void* dst,size_t n){
    id<MTLBuffer> b=c->buffers[@(i)];if (!b || n>b.length)return -1;
    std::memcpy(dst,b.contents,n);return 0;
}
extern "C" int rl_run(Context* c,const Step* steps,int n,int repeats,double* gpu_us,double* wall_us) {
  for (int j=0;j<repeats;j++) @autoreleasepool {
    auto start=std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb=[c->queue commandBuffer];
    // Each encoder is a dependency boundary for its output buffers.
    for(int i=0;i<n;i++) {
        const Step& s=steps[i];NSString *name=[NSString stringWithUTF8String:s.name];
        id<MTLComputePipelineState> ps=c->pipelines[name];
        if(!ps){
            NSError* e=nil;
            id<MTLFunction> fn=[c->library newFunctionWithName:name];
            if(!fn){failure="Missing function: "+std::string(s.name);return -1;}
            ps=[c->device newComputePipelineStateWithFunction:fn error:&e];
            if(!ps){failure=e.localizedDescription.UTF8String;return -1;}c->pipelines[name]=ps;
        }
        if(ps.threadExecutionWidth!=32 || s.threads>ps.maxTotalThreadsPerThreadgroup){failure="Unsupported SIMD width or thread count";return -1;}
        id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];[e setComputePipelineState:ps];
        for(int b=0;b<s.count;b++){
            id<MTLBuffer> buf=c->buffers[@(s.ids[b])];if(!buf){failure="Unbound buffer";return -1;}
            [e setBuffer:buf offset:0 atIndex:b];
        }
        [e setBytes:s.args length:sizeof(s.args) atIndex:s.count];
        [e dispatchThreadgroups:MTLSizeMake(s.groups_x,s.groups_y,1) threadsPerThreadgroup:MTLSizeMake(s.threads,1,1)];
        [e endEncoding];
    }
    [cb commit];[cb waitUntilCompleted];
    if(cb.status!=MTLCommandBufferStatusCompleted){failure=cb.error.localizedDescription.UTF8String;return -1;}
    gpu_us[j]=(cb.GPUEndTime-cb.GPUStartTime)*1.e6;
    wall_us[j]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
  }
  return 0;
}
