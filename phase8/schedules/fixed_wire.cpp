// Physical fixed-step return records; one header, one length, one rANS state.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

constexpr unsigned MASK=1023, NORMAL=1u<<23;
static inline void put32(uint8_t *p, uint32_t x) {
    for (unsigned i=0;i<4;++i) p[i]=uint8_t(x>>(i*8));
}
static inline uint32_t get32(const uint8_t *p) {
    return uint32_t(p[0]) | uint32_t(p[1])<<8 | uint32_t(p[2])<<16 | uint32_t(p[3])<<24;
}
static bool table(const uint16_t *freq, unsigned *cumulative, uint8_t *lut) {
    unsigned sum=0;
    for (unsigned s=0;s<16;++s) {
        if (freq[s]==0 || sum+freq[s]>1024) return false;
        cumulative[s]=sum;
        if (lut) std::fill(lut+sum,lut+sum+freq[s],uint8_t(s));
        sum+=freq[s];
    }
    return sum==1024;
}
extern "C" int emit(const uint8_t *ids, const uint8_t *headers, unsigned n, unsigned w,
                     const uint16_t *f, uint8_t *out, size_t capacity, int64_t *lengths) {
    unsigned starts[16]; if (!table(f,starts,nullptr)) return -1;
    std::vector<uint8_t> scratch(2*w+4);
    size_t pos=0;
    for (unsigned i=0;i<n;++i) {
        auto *end=scratch.data()+scratch.size(),*p=end;
        uint32_t state=NORMAL;
        for (unsigned j=w;j>0;--j) {
            unsigned s=ids[size_t(i)*w+j-1]; if (s>15) return -2;
            uint32_t freq=f[s];
            while(state>=((NORMAL>>10)<<8)*freq) { *--p=uint8_t(state); state>>=8; }
            state=((state/freq)<<10)+state%freq+starts[s];
        }
        p-=4;put32(p,state);
        uint32_t length=uint32_t(end-p), extent=(20+length+3)&~3u;
        if(pos+extent>capacity) return -3;
        std::memcpy(out+pos,headers+i*16,16);
        put32(out+pos+16,length);std::memcpy(out+pos+20,p,length);
        std::fill(out+pos+20+length,out+pos+extent,0);
        lengths[i]=extent;pos+=extent;
    }
    return 0;
}
extern "C" int receive(const uint8_t *wire,size_t bytes,unsigned n,unsigned w,const uint16_t *f,
                        uint8_t *headers,int64_t *lengths,uint8_t *ids) {
    unsigned starts[16];uint8_t lut[1024];if (!table(f,starts,lut)) return -1;
    size_t pos=0;
    for(unsigned i=0;i<n;++i) {
        if(bytes-pos<24) return -2;
        uint32_t length=get32(wire+pos+16);
        if(length<4 || length>bytes-pos-20) return -3;
        size_t extent=(size_t(20)+length+3)&~size_t(3);
        if(extent>bytes-pos) return -4;
        std::memcpy(headers+i*16,wire+pos,16);
        for(size_t k=20+length;k<extent;++k) if(wire[pos+k]) return -5;
        auto *p=wire+pos+20,*end=p+length;
        uint32_t state=get32(p);p+=4;
        if(state<NORMAL || state>=(NORMAL<<8)) return -6;
        for(unsigned j=0;j<w;++j) {
            unsigned m=state&MASK, s=lut[m];ids[size_t(i)*w+j]=uint8_t(s);
            state=f[s]*(state>>10)+m-starts[s];
            while(state<NORMAL) {
                if(p==end) return -7;
                state=state<<8|*p++;
            }
        }
        if(p!=end || state!=NORMAL) return -8;
        lengths[i]=extent;pos+=extent;
    }
    return pos==bytes ? 0:-9;
}
