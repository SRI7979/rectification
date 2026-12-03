// Byte rANS with a 12-bit frequency total. Independent stream per packet.
#include <cstdint>
#include <vector>
#include <algorithm>
constexpr uint32_t M=4096, L=1u<<23;
struct Table {
    uint32_t f[256], c[257];
    void set(const uint16_t* freq) {
        c[0]=0;
        for(int s=0;s<256;s++){f[s]=freq[s]; c[s+1]=c[s]+f[s];}
    }
};
extern "C" int measure(const uint8_t* x,int rows,int width,int contexts,
                       const uint16_t* freq,int32_t* lengths,int verify) {
    std::vector<Table> tables(contexts);
    for(int t=0;t<contexts;t++){
        tables[t].set(freq+t*256);
        if(tables[t].c[256]!=M)return 1;
    }
    for(int r=0;r<rows;r++,x+=width){
        uint32_t state=L;
        std::vector<uint8_t> emitted;
        for(int i=width-1;i>=0;i--){
            const Table& t=tables[contexts==1?0:i/128];
            int s=x[i]; uint32_t f=t.f[s];
            if(!f)return 2;
            while(state>=((L/M)<<8)*f){emitted.push_back(state&255);state>>=8;}
            state=(state/f)*M+state%f+t.c[s];
        }
        lengths[r]=4+emitted.size();
        if(verify && r==0){
            // Write final state little endian followed by the reversed renormalization bytes.
            std::vector<uint8_t> stream;
            for(int j=0;j<4;j++)stream.push_back((state>>(8*j))&255);
            stream.insert(stream.end(),emitted.rbegin(),emitted.rend());
            state=0;for(int j=0;j<4;j++)state|=uint32_t(stream[j])<<(8*j);
            size_t cursor=4;
            for(int i=0;i<width;i++){
                const Table& t=tables[contexts==1?0:i/128];uint32_t slot=state%M;
                int s=std::upper_bound(t.c,t.c+257,slot)-t.c-1;
                if(s!=x[i])return 3;
                state=t.f[s]*(state/M)+slot-t.c[s];
                while(state<L){if(cursor>=stream.size())return 4;state=(state<<8)|stream[cursor++];}
            }
            if(state!=L || cursor!=stream.size())return 5;
        }
    }
    return 0;
}
