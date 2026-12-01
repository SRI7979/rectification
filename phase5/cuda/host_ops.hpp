// Cooperative CPU block simulator for verification only. A single OS thread
// schedules eligible warps independently and yields at warp/block barriers.
#pragma once
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <functional>
#include <ucontext.h>
#include <vector>

#define DEVICE static inline
#define GLOBAL extern "C"
#define SHARED static
namespace sim {
constexpr int lanes=256;
enum Wait {ready, warp_exchange, block_barrier, exited};
inline int lane, block, row, finished;
inline Wait wait[lanes];
inline ucontext_t sched, fiber[lanes];
inline std::function<void()> fn;
inline std::vector<unsigned char> stacks(lanes*16384);
inline uint32_t shared[lanes];

inline void start(int id){fn();wait[id]=exited;++finished;}
inline void suspend(Wait kind){
    wait[lane]=kind;
    swapcontext(&fiber[lane],&sched);
}
inline void run(int blocks,int rows,std::function<void()> call) {
    fn=call;
    const char* override_seed=std::getenv("RECT_FIBER_SEED");
    uint32_t seed=override_seed?uint32_t(std::strtoul(override_seed,nullptr,10)):51064;
    for(row=0;row<rows;++row)for(block=0;block<blocks;++block){
        finished=0;
        for(int i=0;i<lanes;++i){
            wait[i]=ready;getcontext(&fiber[i]);
            fiber[i].uc_stack.ss_sp=stacks.data()+i*16384;
            fiber[i].uc_stack.ss_size=16384;fiber[i].uc_link=&sched;
            makecontext(&fiber[i],reinterpret_cast<void(*)()>(&start),1,i);
        }
        while(finished<lanes){
            // Full CTA barriers release only when every warp has arrived.
            // A warp exchange makes no progress guarantees for the other warps.
            bool blocked=true;
            for(int base=0;base<lanes;base+=32)blocked &= wait[base]==block_barrier;
            if(blocked)for(auto &v:wait)v=ready;
            seed=1664525u*seed+1013904223u;
            int base=-1;
            for(int k=0;k<lanes/32;++k){
                int next=32*((int(seed>>29)+k)%8);
                if(wait[next]==ready || wait[next]==warp_exchange){base=next;break;}
            }
            if(base<0)std::abort();  // Divergent block barrier.
            for(lane=base;lane<base+32;++lane){
                wait[lane]=ready;swapcontext(&sched,&fiber[lane]);
            }
            for(int i=base+1;i<base+32;++i)
                if(wait[i]!=wait[base])std::abort();  // Divergent warp collective.
        }
    }
}
}
DEVICE int lane_x(){return sim::lane;}
DEVICE int tile_x(){return sim::block;}
DEVICE int row_y(){return sim::row;}
DEVICE void barrier(){sim::suspend(sim::block_barrier);}
DEVICE uint32_t exchange_u(uint32_t x,int step){
    sim::shared[lane_x()]=x;sim::suspend(sim::warp_exchange);
    uint32_t v=sim::shared[lane_x()^step];sim::suspend(sim::warp_exchange);return v;
}
DEVICE float exchange(float x,int step){
    uint32_t u;std::memcpy(&u,&x,4);u=exchange_u(u,step);
    std::memcpy(&x,&u,4);return x;
}
DEVICE float root(float x){return std::sqrt(x);}
DEVICE int round_int(float x){return int(std::nearbyint(x));}
DEVICE uint16_t fp16(float x){_Float16 v=(_Float16)x;uint16_t u;std::memcpy(&u,&v,2);return u;}
DEVICE float from16(uint16_t u){_Float16 v;std::memcpy(&v,&u,2);return float(v);}
DEVICE uint16_t bf16(float x){uint32_t u;std::memcpy(&u,&x,4);return uint16_t((u+32767+((u>>16)&1))>>16);}
DEVICE float frombf(uint16_t u){uint32_t b=uint32_t(u)<<16;float x;std::memcpy(&x,&b,4);return x;}
