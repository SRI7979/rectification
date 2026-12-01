// Independent scalar byte-rANS reference, one state per return, a static table per layer.
#include <cstdint>
#include <cstring>
#include <vector>
extern "C" int encode_verify(const uint8_t *codes, int n, int d, const uint16_t *freq,
                              uint32_t *lengths) {
    constexpr uint32_t L=1u<<23, B=10, MASK=(1u<<B)-1;
    uint16_t start[16], symbol[1u<<B]; unsigned cum=0;
    for (unsigned s=0;s<16;++s) {
        start[s]=cum;
        if (!freq[s] || cum+freq[s]>1u<<B) return -1;
        for (unsigned j=0;j<freq[s];++j) symbol[cum+j]=s;
        cum+=freq[s];
    }
    if (cum!=1u<<B) return -2;
    std::vector<uint8_t> stream(2*d+4);
    for (int i=0;i<n;++i) {
        const uint8_t *row=codes+size_t(i)*d;
        uint8_t *end=stream.data()+stream.size(), *p=end;
        uint32_t x=L;
        for (int j=d-1;j>=0;--j) {
            const unsigned s=row[j];
            if (s>=16) return -3;
            uint32_t f=freq[s], threshold=((L>>B)<<8)*f;
            while (x>=threshold) {*--p=uint8_t(x); x>>=8;}
            x=((x/f)<<B)+(x%f)+start[s];
        }
        p-=4;
        for (int j=0;j<4;++j) p[j]=uint8_t(x>>(8*j));
        lengths[i]=uint32_t(end-p);
        x=uint32_t(p[0]) | (uint32_t(p[1])<<8) | (uint32_t(p[2])<<16) | (uint32_t(p[3])<<24);
        p+=4;
        for (int j=0;j<d;++j) {
            unsigned m=x&MASK, s=symbol[m];
            if (s!=row[j]) return -4;
            x=freq[s]*(x>>B)+m-start[s];
            while (x<L) {if (p==end) return -5; x=(x<<8)|*p++;}
        }
        if (p!=end || x!=L) return -6;
    }
    return 0;
}
