#define RECT_HOST
#include "returns.cu"
extern "C" void cpu_encode(int m,const void* y,int dtype,const float* pred,const int* token,
        const int* send,const int* slot,const u8* flag,i8* q1,u16* s1,i8* q2,u16* s2,
        int cap,int w,int nr,int layer,float gain,float beta,const float* book,const float* sign,
        u8* pack,float* dec){
    sim::run(w/tile,m,[&]{encode_returns(y,dtype,pred,token,send,slot,flag,q1,s1,q2,s2,
                 cap,w,nr,layer,gain,beta,book,sign,pack,dec);});
}
extern "C" void cpu_decode(int m,const u8* p,const float* pred,int w,const float* book,
        const float* sign,float* out){
    sim::run(w/tile,m,[&]{decode_returns(p,pred,w,book,sign,out);});
}
extern "C" void cpu_combine(int n,const u8* p,const int* idx,const u16* local,const int* homes,
        const float* pred,int m,int w,int nr,const float* book,const float* sign,u16* out){
    sim::run(w/tile,n,[&]{combine_returns(p,idx,local,homes,pred,m,w,nr,book,sign,out);});
}
