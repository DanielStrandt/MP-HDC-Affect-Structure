// MP-HDC V12: deterministic native accumulation, lexical sketches, binary search.
// No fast-math: preserve V11 sorted feature accumulation and tie handling.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <queue>
#include <utility>
#include <new>
#if defined(_MSC_VER)
#include <intrin.h>
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#endif
API int v12_abi(){return 1201;}
static uint64_t mix(uint64_t x){x=(x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);x=(x^(x>>27))*UINT64_C(0x94d049bb133111eb);return x^(x>>31);}
static int16_t tap(uint64_t h){int p=int(h&1023)+1;return int16_t((h>>63)?p:-p);}
API int v12_build_taps(const uint64_t* keys,int n,const uint64_t* salts,int16_t* out){
    if(n<0||!salts||(!keys&&n)||(!out&&n))return -1;
    for(int i=0;i<n;++i)for(int j=0;j<32;++j)out[size_t(i)*32+j]=tap(mix(keys[i]^salts[j]));
    return 0;
}
struct Feature{uint64_t key;uint32_t index;uint32_t count;};
static_assert(sizeof(Feature)==16,"feature ABI");
static_assert(offsetof(Feature,index)==8 && offsetof(Feature,count)==12,"feature fields");
static int project(const Feature* f,int n,const int16_t* taps,const double* roots,int known,const uint64_t* salts,const uint8_t* tie,double fallback,uint8_t* out){
    if(n<0||known<0||!out||!tie||!salts||(!f&&n)||((!taps||!roots)&&known))return -1;
    std::memset(out,0,128);if(!n)return 0;
    double a[1024]={};
    for(int i=0;i<n;++i){
        const auto &v=f[i];if(!v.count)return -2;
        bool cached=v.index!=UINT32_MAX;
        if(cached&&v.index>=uint32_t(known))return -3;
        double t=double(v.count);double w=((2.2*t)/(1.2+t))*(cached?roots[v.index]:fallback);
        const int16_t* row=cached?taps+size_t(v.index)*32:nullptr;
        for(int j=0;j<32;++j){int k=cached?int(row[j]):int(tap(mix(v.key^salts[j])));if(k>0)a[k-1]+=w;else a[-k-1]-=w;}
    }
    for(int h=1;h<1024;h*=2)for(int s=0;s<1024;s+=2*h)for(int j=0;j<h;++j){double x=a[s+j],y=a[s+j+h];a[s+j]=x+y;a[s+j+h]=x-y;}
    for(int j=0;j<1024;++j){bool bit=a[j]==0?tie[j]!=0:a[j]>0;if(bit)out[j>>3]|=uint8_t(1u<<(j&7));}
    return 0;
}
API int v12_project(const Feature* f,int n,const int16_t* taps,const double* roots,int known,const uint64_t* salts,const uint8_t* tie,double fallback,uint8_t* out){return project(f,n,taps,roots,known,salts,tie,fallback,out);}
// Aggregate rows in original token order, after removal of UNK. Pad rows in
// the original batched path contribute zero. Accumulators are safe <=1024 tokens.
API int v12_aggregate(const int32_t* ids,const int32_t* off,int n,const int8_t* lex,const int8_t* ctx,const int32_t* roles,int vocab,int lw,int cw,int pad,int unk,float* lout,float* zout){
    if(n<0||vocab<=0||lw<=0||cw<=0||lw>8192||cw>8192||!ids||!off||!lex||!ctx||!roles||!lout||!zout||off[0]!=0)return -1;
    try{
        std::vector<int32_t> L(lw),Z(size_t(cw)*4);
        const int r1=1%cw,r17=17%cw;
        for(int i=0;i<n;++i){
            int start=off[i],len=off[i+1]-start;if(start<0||len<0||len>1024)return -2;
            std::fill(L.begin(),L.end(),0);std::fill(Z.begin(),Z.end(),0);int count=0;
            int32_t* a=Z.data();int32_t* b=a+cw;int32_t* c=b+cw;int32_t* d=c+cw;
            const int8_t* prev=nullptr;const int8_t* prev2=nullptr;
            for(int p=0;p<len;++p){int id=ids[start+p];if(id<0||id>=vocab)return -3;count+=id!=pad&&id!=unk;
                const int8_t* le=lex+size_t(id)*lw;const int8_t* x=ctx+size_t(id)*cw;const int32_t* r=roles+size_t(p&7)*cw;
                for(int j=0;j<lw;++j)L[j]+=le[j];
                for(int j=0;j<cw;++j){a[j]+=x[j];b[j]+=int32_t(x[j])*r[j];}
                if(prev){for(int j=0;j<r1;++j)c[j]+=int32_t(x[j])*prev[j+cw-r1];for(int j=r1;j<cw;++j)c[j]+=int32_t(x[j])*prev[j-r1];}
                if(prev2){for(int j=0;j<r17;++j)d[j]+=int32_t(x[j])*prev2[j+cw-r17];for(int j=r17;j<cw;++j)d[j]+=int32_t(x[j])*prev2[j-r17];}
                prev2=prev;prev=x;
            }
            count=std::max(count,1);float* lo=lout+size_t(i)*lw;float* zo=zout+size_t(i)*cw*4;
            for(int j=0;j<lw;++j)lo[j]=float(L[j]);
            const float den1=64.f*count,den2=1024.f*count;
            for(int j=0;j<2*cw;++j)zo[j]=float(Z[j])/den1;
            for(int j=2*cw;j<4*cw;++j)zo[j]=float(Z[j])/den2;
        }
        return 0;
    }catch(const std::bad_alloc&){return -4;}
}
API int v12_pack(const float* logits,int n,int planes,uint8_t* out){
    if(n<0||planes<1||planes>5||!logits||!out)return -1;
    size_t k=size_t(n)*planes*128;
    for(size_t i=0;i<k;++i){uint8_t v=0;for(int j=0;j<8;++j)v|=uint8_t((logits[8*i+j]>=0.f)?1u<<j:0);out[i]=v;}return 0;
}
static inline uint64_t read64(const uint8_t* p){uint64_t x;std::memcpy(&x,p,8);return x;}
static inline int popsoft(uint64_t x){x-=((x>>1)&UINT64_C(0x5555555555555555));x=(x&UINT64_C(0x3333333333333333))+((x>>2)&UINT64_C(0x3333333333333333));x=(x+(x>>4))&UINT64_C(0x0f0f0f0f0f0f0f0f);return int((x*UINT64_C(0x0101010101010101))>>56);}
API int v12_popcnt(){
#if defined(_MSC_VER) && (defined(_M_X64)||defined(_M_IX86))
    int r[4];__cpuid(r,1);return (r[2]>>23)&1;
#elif defined(__x86_64__) || defined(__i386__)
    unsigned a,b,c,d;if(!__get_cpuid(1,&a,&b,&c,&d))return 0;return (c>>23)&1;
#else
    return 0;
#endif
}
// GCC/Clang's target attribute keeps the fallback portable. MSVC intrinsics
// are only executed when CPUID confirms support.
#if defined(_MSC_VER) && defined(_M_X64)
static inline int ph(uint64_t x){return int(__popcnt64(x));}
#elif defined(_MSC_VER) && defined(_M_IX86)
static inline int ph(uint64_t x){return int(__popcnt(uint32_t(x))+__popcnt(uint32_t(x>>32)));}
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("popcnt"))) static int ph(uint64_t x){return __builtin_popcountll(x);}
#else
static inline int ph(uint64_t x){return popsoft(x);}
#endif
// Avoid per-word indirect dispatch. On GCC x86 the targeted function below
// includes the whole 1024-bit loop so the popcount can be inlined.
#if !defined(_MSC_VER) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("popcnt")))
#endif
static int hd_hw(const uint8_t* a,const uint8_t* b){int v=0;for(int k=0;k<128;k+=8)v+=ph(read64(a+k)^read64(b+k));return v;}
static int hd_sw(const uint8_t* a,const uint8_t* b){int v=0;for(int k=0;k<128;k+=8)v+=popsoft(read64(a+k)^read64(b+k));return v;}
API int v12_scan4(const uint8_t* q,const uint8_t* docs,int n,int32_t* out){if(n<0||!q||!docs||!out)return -1;auto hd=v12_popcnt()?hd_hw:hd_sw;
    for(int i=0;i<n;++i)for(int p=0;p<4;++p)out[size_t(i)*4+p]=hd(q+p*128,docs+size_t(i)*640+p*128);return 0;}
API int v12_topk(const uint8_t* q,const uint8_t* docs,int n,const int32_t* weights,int excluded,int k,int32_t* out){
    if(n<0||!q||!docs||!weights||!out||k<0||k>n-(excluded>=0&&excluded<n))return -1;
    for(int p=0;p<5;++p)if(weights[p]<0||weights[p]>1024)return -2;
    if(!k)return 0;
    auto hd=v12_popcnt()?hd_hw:hd_sw;
    try{
        using Pair=std::pair<int,int>;std::priority_queue<Pair> heap;
        for(int i=0;i<n;++i){if(i==excluded)continue;int dist=0;const uint8_t* d=docs+size_t(i)*640;
            for(int p=0;p<5;++p)if(weights[p])dist+=weights[p]*hd(q+p*128,d+p*128);
            Pair x(dist,i);if(int(heap.size())<k)heap.push(x);else if(x<heap.top()){heap.pop();heap.push(x);}
        }
        for(int i=k-1;i>=0;--i){out[i]=heap.top().second;heap.pop();}return 0;
    }catch(const std::bad_alloc&){return -3;}
}
// V13 additions: exact lexical feature construction and split-layout search.
#include <array>
#include <string>
#include <string_view>
#include <unordered_map>
#include <map>
#include <limits>
#include <stdexcept>
API int v13_abi(){return 1301;}
// RFC 7693 BLAKE2b, digest length 8, 8-byte little-endian personalization.
// Matches hashlib.blake2b(utf8,digest_size=8,person=seed.to_bytes(8,'little')).
static const uint64_t IV13[8]={UINT64_C(0x6a09e667f3bcc908),UINT64_C(0xbb67ae8584caa73b),UINT64_C(0x3c6ef372fe94f82b),UINT64_C(0xa54ff53a5f1d36f1),UINT64_C(0x510e527fade682d1),UINT64_C(0x9b05688c2b3e6c1f),UINT64_C(0x1f83d9abfb41bd6b),UINT64_C(0x5be0cd19137e2179)};
static const uint8_t SIG13[12][16]={
 {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},{14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},{11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4},{7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8},{9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13},{2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9},{12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11},{13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10},{6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5},{10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0},{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},{14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3}};
static inline uint64_t rr13(uint64_t x,int n){return (x>>n)|(x<<(64-n));}
static void bc13(uint64_t* h,const uint8_t* block,uint64_t total,bool last){
 uint64_t m[16],v[16];for(int i=0;i<16;++i)m[i]=read64(block+8*i);for(int i=0;i<8;++i){v[i]=h[i];v[i+8]=IV13[i];}v[12]^=total;if(last)v[14]=~v[14];
 auto g=[&](int a,int b,int c,int d,uint64_t x,uint64_t y){v[a]+=v[b]+x;v[d]=rr13(v[d]^v[a],32);v[c]+=v[d];v[b]=rr13(v[b]^v[c],24);v[a]+=v[b]+y;v[d]=rr13(v[d]^v[a],16);v[c]+=v[d];v[b]=rr13(v[b]^v[c],63);};
 for(int r=0;r<12;++r){const auto*s=SIG13[r];g(0,4,8,12,m[s[0]],m[s[1]]);g(1,5,9,13,m[s[2]],m[s[3]]);g(2,6,10,14,m[s[4]],m[s[5]]);g(3,7,11,15,m[s[6]],m[s[7]]);g(0,5,10,15,m[s[8]],m[s[9]]);g(1,6,11,12,m[s[10]],m[s[11]]);g(2,7,8,13,m[s[12]],m[s[13]]);g(3,4,9,14,m[s[14]],m[s[15]]);}
 for(int i=0;i<8;++i)h[i]^=v[i]^v[i+8];
}
static uint64_t key13(std::string_view s,uint64_t seed){uint64_t h[8];std::copy(IV13,IV13+8,h);h[0]^=UINT64_C(0x01010008);h[6]^=seed;uint64_t total=0;while(s.size()>128){total+=128;bc13(h,reinterpret_cast<const uint8_t*>(s.data()),total,false);s.remove_prefix(128);}uint8_t b[128]={};if(!s.empty())std::memcpy(b,s.data(),s.size());bc13(h,b,total+s.size(),true);return h[0];}
API uint64_t v13_hash(const char* s,int n,uint64_t seed){return n<0?0:key13(std::string_view(s,size_t(n)),seed);}
using SV13=std::string_view;
// Native table references Python-owned immutable tap/root arrays. The string
// blob is owned by this object. Views remain valid for its lifetime.
struct Dict13{
 std::string blob;std::vector<SV13> keys;std::unordered_map<SV13,uint32_t> index;
 const int16_t* taps;const double* roots;const uint64_t* salts;const uint8_t* tie;double fallback;uint64_t seed;
 Dict13(const char* s,int bytes,int n,const int16_t* t,const double* r,const uint64_t* a,const uint8_t* b,double f,uint64_t z):blob(s,size_t(bytes)),taps(t),roots(r),salts(a),tie(b),fallback(f),seed(z){
  keys.reserve(n);index.reserve(n);size_t pos=0;for(int i=0;i<n;++i){size_t end=blob.find('\0',pos);if(end==std::string::npos)throw std::invalid_argument("bad table");SV13 k(blob.data()+pos,end-pos);if(i&&!(keys.back()<k))throw std::invalid_argument("unsorted table");keys.push_back(k);index.emplace(k,uint32_t(i));pos=end+1;}if(pos!=blob.size())throw std::invalid_argument("table length");
 }
 uint32_t find(SV13 s)const{auto it=index.find(s);return it==index.end()?UINT32_MAX:it->second;}
 Feature feat(SV13 s,uint32_t n)const{uint32_t i=find(s);return {i==UINT32_MAX?key13(s,seed):0,i,n};}
 int proj(const std::vector<Feature>& f,uint8_t* out)const{return project(f.data(),int(f.size()),taps,roots,int(keys.size()),salts,tie,fallback,out);}
};
// Same 96-codepoint limit and per-word distinct boundary trigrams as V11.
static std::vector<std::string> grams13(SV13 w){
 size_t j=0;int cp=0;while(j<w.size()&&cp<96){++j;while(j<w.size()&&(uint8_t(w[j])&192)==128)++j;++cp;}
 std::string a="^";a.append(w.data(),j);a.push_back('$');std::vector<size_t> offs;offs.reserve(cp+3);for(size_t i=0;i<a.size();++i)if((uint8_t(a[i])&192)!=128)offs.push_back(i);offs.push_back(a.size());std::vector<std::string> g;for(size_t i=0;i+3<offs.size();++i)g.push_back(a.substr(offs[i],offs[i+3]-offs[i]));std::sort(g.begin(),g.end());g.erase(std::unique(g.begin(),g.end()),g.end());return g;
}
struct Lex13{
 Dict13 word,ch;std::vector<uint32_t> gramoff,gramids;
 Lex13(const char*w,int wb,int wn,const int16_t*wt,const double*wr,const uint64_t*ws,const uint8_t*wi,double wf,uint64_t wz,const char*c,int cb,int cn,const int16_t*ct,const double*cr,const uint64_t*cs,const uint8_t*ci,double cf,uint64_t cz):word(w,wb,wn,wt,wr,ws,wi,wf,wz),ch(c,cb,cn,ct,cr,cs,ci,cf,cz){
  gramoff.reserve(wn+1);for(auto s:word.keys){gramoff.push_back(uint32_t(gramids.size()));auto g=grams13(s);bool all=true;for(auto &x:g)if(ch.find(x)==UINT32_MAX){all=false;break;}if(!all)gramids.push_back(UINT32_MAX);else for(auto &x:g)gramids.push_back(ch.find(x));}gramoff.push_back(uint32_t(gramids.size()));
 }
 int encode(SV13 s,uint8_t*out)const{
  // Input is a space-separated sequence of words produced by the exact
  // Python NFKC/casefold/regex path, NOT raw text or WordPiece fragments.
  std::vector<SV13> words;size_t p=0;while(p<s.size()){size_t e=s.find(' ',p);if(e==SV13::npos)e=s.size();if(e>p)words.emplace_back(s.data()+p,e-p);p=e+1;}std::sort(words.begin(),words.end());
  std::vector<Feature> w;w.reserve(words.size());std::vector<std::pair<uint32_t,uint32_t>> known;known.reserve(words.size()*8);std::map<std::string,uint32_t> unknown;
  for(size_t i=0;i<words.size();){size_t end=i+1;while(end<words.size()&&words[end]==words[i])++end;uint32_t n=uint32_t(end-i);auto f=word.feat(words[i],n);w.push_back(f);bool cached=false;
   if(f.index!=UINT32_MAX){auto a=gramoff[f.index],b=gramoff[f.index+1];if(a==b||gramids[a]!=UINT32_MAX){for(auto k=a;k<b;++k)known.emplace_back(gramids[k],n);cached=true;}}
   if(!cached)for(auto&g:grams13(words[i])){auto k=ch.find(g);if(k==UINT32_MAX)unknown[g]+=n;else known.emplace_back(k,n);}i=end;
  }
  std::sort(known.begin(),known.end());std::vector<Feature> c;c.reserve(known.size()+unknown.size());auto it=unknown.begin();for(size_t i=0;i<known.size();){auto k=known[i].first;while(it!=unknown.end()&&SV13(it->first)<ch.keys[k]){c.push_back({key13(it->first,ch.seed),UINT32_MAX,it->second});++it;}uint32_t n=0;do{n+=known[i++].second;}while(i<known.size()&&known[i].first==k);c.push_back({0,k,n});}for(;it!=unknown.end();++it)c.push_back({key13(it->first,ch.seed),UINT32_MAX,it->second});
  int r=word.proj(w,out);return r?r:ch.proj(c,out+128);
 }
};
API void* v13_lex_new(const char*w,int wb,int wn,const int16_t*wt,const double*wr,const uint64_t*ws,const uint8_t*wi,double wf,uint64_t wz,const char*c,int cb,int cn,const int16_t*ct,const double*cr,const uint64_t*cs,const uint8_t*ci,double cf,uint64_t cz){try{if(wb<0||cb<0||wn<0||cn<0)return nullptr;return new Lex13(w,wb,wn,wt,wr,ws,wi,wf,wz,c,cb,cn,ct,cr,cs,ci,cf,cz);}catch(...){return nullptr;}}
API void v13_lex_free(void* h){delete static_cast<Lex13*>(h);}
API uint64_t v13_lex_payload(void*h){if(!h)return 0;auto&x=*static_cast<Lex13*>(h);return x.word.blob.size()+x.ch.blob.size()+sizeof(SV13)*(x.word.keys.capacity()+x.ch.keys.capacity())+4*(x.gramoff.capacity()+x.gramids.capacity());}
API int v13_lex_encode(void*h,const char*s,const int32_t*off,int n,uint8_t*out){if(!h||!s||!off||!out||n<0||off[0])return -1;try{auto&x=*static_cast<Lex13*>(h);for(int i=0;i<n;++i){if(off[i]<0||off[i+1]<off[i])return -2;int r=x.encode(SV13(s+off[i],size_t(off[i+1]-off[i])),out+size_t(i)*256);if(r)return r;}return 0;}catch(...){return -3;}}
// Exactly 640 bytes per document: hot P1/P3, cold P2/P4, reserved P5.
API int v13_split(const uint8_t* d,int n,uint8_t*hot,uint8_t*cold,uint8_t*p5){if(n<0||!d||!hot||!cold||!p5)return -1;for(int i=0;i<n;++i){auto s=d+size_t(i)*640;auto h=hot+size_t(i)*256;auto c=cold+size_t(i)*256;std::memcpy(h,s,128);std::memcpy(h+128,s+256,128);std::memcpy(c,s+128,128);std::memcpy(c+128,s+384,128);std::memcpy(p5+size_t(i)*128,s+512,128);}return 0;}
// Stable bounded-integer counting selection. No heap and no full sort.
static void select13(const std::vector<uint16_t>&d,int ex,int k,int maxd,int32_t*out){if(!k)return;std::array<int,6145> hist{};for(int i=0;i<int(d.size());++i)if(i!=ex)++hist[d[i]];int pos=0,bound=0;for(;bound<=maxd;++bound){int n=hist[bound];hist[bound]=pos;pos+=n;if(pos>=k)break;}for(int i=0;i<int(d.size());++i)if(i!=ex&&d[i]<=bound){int p=hist[d[i]]++;if(p<k)out[p]=i;}}
// mode 0 base, 1 P3, 2 full hybrid, 3 hot candidate ranking, 4 P1 only.
API int v13_search(const uint8_t*q,const uint8_t*h,const uint8_t*c,int n,int ex,int mode,int k,int32_t*out){if(n<0||!q||!h||!c||!out||mode<0||mode>4||k<0||k>n-(ex>=0&&ex<n))return -1;try{auto hd=v12_popcnt()?hd_hw:hd_sw;std::vector<uint16_t>d(n);for(int i=0;i<n;++i){auto a=h+size_t(i)*256;auto b=c+size_t(i)*256;int x=hd(q,a);if(mode==4){}else if(mode==3)x+=hd(q+256,a+128);else{x+=2*hd(q+128,b);if(mode>=1)x+=2*hd(q+256,a+128);if(mode==2)x+=hd(q+384,b+128);}d[i]=uint16_t(x);}select13(d,ex,k,mode==4?1024:mode==3?2048:mode==0?3072:mode==1?5120:6144,out);return 0;}catch(...){return -2;}}
API int v13_refine(const uint8_t*q,const uint8_t*h,const uint8_t*c,int n,const int32_t*ids,int m,int k,int32_t*out){if(!q||!h||!c||!ids||!out||n<0||m<0||k<0||k>m)return -1;try{auto hd=v12_popcnt()?hd_hw:hd_sw;std::vector<std::pair<int,int>> d;d.reserve(m);for(int j=0;j<m;++j){int i=ids[j];if(i<0||i>=n)return -2;auto a=h+size_t(i)*256;auto b=c+size_t(i)*256;int x=hd(q,a)+2*hd(q+128,b)+2*hd(q+256,a+128)+hd(q+384,b+128);d.emplace_back(x,i);}if(k){std::partial_sort(d.begin(),d.begin()+k,d.end());for(int j=0;j<k;++j)out[j]=d[j].second;}return 0;}catch(...){return -3;}}

// Compact open-addressed dictionary. Stable sorted term IDs, full byte equality.
struct Dict14 {
 std::string blob; std::vector<uint32_t> offsets, slots;
 const int16_t* taps; const double* roots; const uint64_t* salts; const uint8_t* tie; double fallback; uint64_t seed;
 static uint64_t hash(SV13 s){uint64_t h=UINT64_C(14695981039346656037);for(unsigned char c:s){h^=c;h*=UINT64_C(1099511628211);}return mix(h);}
 size_t size()const{return offsets.size()-1;}
 SV13 key(size_t i)const{return SV13(blob.data()+offsets[i],offsets[i+1]-offsets[i]-1);}
 Dict14(const char*s,int bytes,int n,const int16_t*t,const double*r,const uint64_t*a,const uint8_t*b,double f,uint64_t z):blob(s,size_t(bytes)),taps(t),roots(r),salts(a),tie(b),fallback(f),seed(z){
  size_t cap=1;while(cap<size_t(n)*4/3+1)cap*=2; slots.assign(cap,UINT32_MAX);offsets.reserve(size_t(n)+1);size_t p=0;
  for(int i=0;i<n;++i){size_t end=blob.find('\0',p);if(end==std::string::npos)throw std::invalid_argument("bad compact table");offsets.push_back(uint32_t(p));SV13 k(blob.data()+p,end-p);if(i&&!(key(i-1)<k))throw std::invalid_argument("unsorted compact table");size_t h=hash(k)&(cap-1);while(slots[h]!=UINT32_MAX)h=(h+1)&(cap-1);slots[h]=uint32_t(i);p=end+1;}
  offsets.push_back(uint32_t(p));if(p!=blob.size())throw std::invalid_argument("compact table length");
 }
 uint32_t find(SV13 s)const{size_t h=hash(s)&(slots.size()-1);while(slots[h]!=UINT32_MAX){auto i=slots[h];if(key(i)==s)return i;h=(h+1)&(slots.size()-1);}return UINT32_MAX;}
 Feature feat(SV13 s,uint32_t n)const{uint32_t i=find(s);return {i==UINT32_MAX?key13(s,seed):0,i,n};}
 int proj(const std::vector<Feature>& f,uint8_t*out)const{return project(f.data(),int(f.size()),taps,roots,int(size()),salts,tie,fallback,out);}
 uint64_t payload()const{return blob.capacity()+1+4*(offsets.capacity()+slots.capacity());}
};
struct Lex14{
 Dict14 word,ch;std::vector<uint32_t> gramoff,gramids;std::vector<uint16_t> narrow;bool small;
 size_t links()const{return small?narrow.size():gramids.size();}
 void push(uint32_t x){if(small)narrow.push_back(x==UINT32_MAX?UINT16_MAX:uint16_t(x));else gramids.push_back(x);}
 uint32_t get(size_t i)const{return small?(narrow[i]==UINT16_MAX?UINT32_MAX:uint32_t(narrow[i])):gramids[i];}
 Lex14(const char*w,int wb,int wn,const int16_t*wt,const double*wr,const uint64_t*ws,const uint8_t*wi,double wf,uint64_t wz,const char*c,int cb,int cn,const int16_t*ct,const double*cr,const uint64_t*cs,const uint8_t*ci,double cf,uint64_t cz):word(w,wb,wn,wt,wr,ws,wi,wf,wz),ch(c,cb,cn,ct,cr,cs,ci,cf,cz){
  small=cn<65535;gramoff.reserve(wn+1);for(size_t i=0;i<word.size();++i){gramoff.push_back(uint32_t(links()));auto g=grams13(word.key(i));bool all=true;for(auto &x:g)if(ch.find(x)==UINT32_MAX){all=false;break;}if(!all)push(UINT32_MAX);else for(auto &x:g)push(ch.find(x));}gramoff.push_back(uint32_t(links()));narrow.shrink_to_fit();gramids.shrink_to_fit();
 }
 int encode(SV13 s,uint8_t*out)const{
  // Input is a space-separated sequence of words produced by the exact
  // Python NFKC/casefold/regex path, NOT raw text or WordPiece fragments.
  std::vector<SV13> words;size_t p=0;while(p<s.size()){size_t e=s.find(' ',p);if(e==SV13::npos)e=s.size();if(e>p)words.emplace_back(s.data()+p,e-p);p=e+1;}std::sort(words.begin(),words.end());
  std::vector<Feature> w;w.reserve(words.size());std::vector<std::pair<uint32_t,uint32_t>> known;known.reserve(words.size()*8);std::map<std::string,uint32_t> unknown;
  for(size_t i=0;i<words.size();){size_t end=i+1;while(end<words.size()&&words[end]==words[i])++end;uint32_t n=uint32_t(end-i);auto f=word.feat(words[i],n);w.push_back(f);bool cached=false;
   if(f.index!=UINT32_MAX){auto a=gramoff[f.index],b=gramoff[f.index+1];if(a==b||get(a)!=UINT32_MAX){for(auto k=a;k<b;++k)known.emplace_back(get(k),n);cached=true;}}
   if(!cached)for(auto&g:grams13(words[i])){auto k=ch.find(g);if(k==UINT32_MAX)unknown[g]+=n;else known.emplace_back(k,n);}i=end;
  }
  std::sort(known.begin(),known.end());std::vector<Feature> c;c.reserve(known.size()+unknown.size());auto it=unknown.begin();for(size_t i=0;i<known.size();){auto k=known[i].first;while(it!=unknown.end()&&SV13(it->first)<ch.key(k)){c.push_back({key13(it->first,ch.seed),UINT32_MAX,it->second});++it;}uint32_t n=0;do{n+=known[i++].second;}while(i<known.size()&&known[i].first==k);c.push_back({0,k,n});}for(;it!=unknown.end();++it)c.push_back({key13(it->first,ch.seed),UINT32_MAX,it->second});
  int r=word.proj(w,out);return r?r:ch.proj(c,out+128);
 }
};
API void* v14_lex_new(const char*w,int wb,int wn,const int16_t*wt,const double*wr,const uint64_t*ws,const uint8_t*wi,double wf,uint64_t wz,const char*c,int cb,int cn,const int16_t*ct,const double*cr,const uint64_t*cs,const uint8_t*ci,double cf,uint64_t cz){try{if(wb<0||cb<0||wn<0||cn<0)return nullptr;return new Lex14(w,wb,wn,wt,wr,ws,wi,wf,wz,c,cb,cn,ct,cr,cs,ci,cf,cz);}catch(...){return nullptr;}}
API void v14_lex_free(void* h){delete static_cast<Lex14*>(h);}
API uint64_t v14_lex_payload(void*h){if(!h)return 0;auto&x=*static_cast<Lex14*>(h);return x.word.payload()+x.ch.payload()+4*(x.gramoff.capacity()+x.gramids.capacity())+2*x.narrow.capacity();}
API int v14_lex_encode(void*h,const char*s,const int32_t*off,int n,uint8_t*out){if(!h||!s||!off||!out||n<0||off[0])return -1;try{auto&x=*static_cast<Lex14*>(h);for(int i=0;i<n;++i){if(off[i]<0||off[i+1]<off[i])return -2;int r=x.encode(SV13(s+off[i],size_t(off[i+1]-off[i])),out+size_t(i)*256);if(r)return r;}return 0;}catch(...){return -3;}}
// V14: guarded single-row FP32 heads. No fast-math or FMA contraction.
// AVX2 isolated to one function; the rest of the DLL works on baseline x64.
#include <cfloat>
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define V14_X86 1
#endif
#if defined(_WIN32) && defined(_MSC_VER)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
API int v14_abi(){return 1401;}
API int v14_avx2(){
#if defined(V14_X86) && defined(_MSC_VER)
 // Windows reports CPU and OS-enabled AVX2 support. No global /arch:AVX2.
 #if defined(PF_AVX2_INSTRUCTIONS_AVAILABLE)
 return IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE)!=0;
 #else
 return 0;
 #endif
#elif defined(V14_X86) && (defined(__GNUC__) || defined(__clang__))
 __builtin_cpu_init();return __builtin_cpu_supports("avx2")!=0;
#else
 return 0;
#endif
}
static void mv14_scalar(const float*x,const float*w,const float*b,int ni,int no,float*y){
 std::fill(y,y+no,0.f);for(int i=0;i<ni;++i){float a=x[i];auto row=w+size_t(i)*no;for(int j=0;j<no;++j)y[j]+=a*row[j];}if(b)for(int j=0;j<no;++j)y[j]+=b[j];
}
#if defined(V14_X86)
#if !defined(_MSC_VER)
__attribute__((target("avx2")))
#endif
static void mv14_avx(const float*x,const float*w,const float*b,int ni,int no,float*y){
 // Contiguous input-major streaming. Output vector stays in L1.
 std::fill(y,y+no,0.f);for(int i=0;i<ni;++i){auto v=_mm256_set1_ps(x[i]);auto p=w+size_t(i)*no;int j=0;for(;j+31<no;j+=32){for(int k=0;k<32;k+=8){auto a=_mm256_loadu_ps(y+j+k);a=_mm256_add_ps(a,_mm256_mul_ps(v,_mm256_loadu_ps(p+j+k)));_mm256_storeu_ps(y+j+k,a);}}for(;j+7<no;j+=8)_mm256_storeu_ps(y+j,_mm256_add_ps(_mm256_loadu_ps(y+j),_mm256_mul_ps(v,_mm256_loadu_ps(p+j))));for(;j<no;++j)y[j]+=x[i]*p[j];}if(b)for(int j=0;j<no;++j)y[j]+=b[j];_mm256_zeroupper();
}
#if !defined(_MSC_VER)
__attribute__((target("avx2")))
#endif
static void mv14_packed(const float*x,const float*w,const float*b,int ni,int no,float*y){
 // Weights prepacked as [output block of 64, input row, 64].
 // Each tile streams contiguously and accumulates eight independent registers.
 int j=0;for(;j+63<no;j+=64){__m256 a=_mm256_setzero_ps(),c=a,d=a,e=a,f=a,g=a,h=a,k=a;auto p=w+size_t(j/64)*ni*64;for(int i=0;i<ni;++i,p+=64){auto t=_mm256_set1_ps(x[i]);a=_mm256_add_ps(a,_mm256_mul_ps(t,_mm256_loadu_ps(p)));c=_mm256_add_ps(c,_mm256_mul_ps(t,_mm256_loadu_ps(p+8)));d=_mm256_add_ps(d,_mm256_mul_ps(t,_mm256_loadu_ps(p+16)));e=_mm256_add_ps(e,_mm256_mul_ps(t,_mm256_loadu_ps(p+24)));f=_mm256_add_ps(f,_mm256_mul_ps(t,_mm256_loadu_ps(p+32)));g=_mm256_add_ps(g,_mm256_mul_ps(t,_mm256_loadu_ps(p+40)));h=_mm256_add_ps(h,_mm256_mul_ps(t,_mm256_loadu_ps(p+48)));k=_mm256_add_ps(k,_mm256_mul_ps(t,_mm256_loadu_ps(p+56)));}if(b){a=_mm256_add_ps(a,_mm256_loadu_ps(b+j));c=_mm256_add_ps(c,_mm256_loadu_ps(b+j+8));d=_mm256_add_ps(d,_mm256_loadu_ps(b+j+16));e=_mm256_add_ps(e,_mm256_loadu_ps(b+j+24));f=_mm256_add_ps(f,_mm256_loadu_ps(b+j+32));g=_mm256_add_ps(g,_mm256_loadu_ps(b+j+40));h=_mm256_add_ps(h,_mm256_loadu_ps(b+j+48));k=_mm256_add_ps(k,_mm256_loadu_ps(b+j+56));}_mm256_storeu_ps(y+j,a);_mm256_storeu_ps(y+j+8,c);_mm256_storeu_ps(y+j+16,d);_mm256_storeu_ps(y+j+24,e);_mm256_storeu_ps(y+j+32,f);_mm256_storeu_ps(y+j+40,g);_mm256_storeu_ps(y+j+48,h);_mm256_storeu_ps(y+j+56,k);}
 int block=j/64;for(;j<no;++j){float a=0;for(int i=0;i<ni;++i)a+=x[i]*w[(size_t(block)*ni+i)*64+(j&63)];y[j]=b?a+b[j]:a;}_mm256_zeroupper();
}
#endif
static void norm14(const float*x,int n,int width,float*y){float s=0;for(int i=0;i<n;++i)s+=x[i]*x[i];float scale=std::sqrt(float(width))/std::max(std::sqrt(s),1e-8f);for(int i=0;i<n;++i)y[i]=x[i]*scale;}
// W matrices are input-major contiguous, head has ONLY original P1/P5.
// Return 1 if a near-zero or nonfinite logit makes the result unsafe; caller
// falls back to the original BLAS path for that row. Guard is an empirical
// safety margin, not a formal bound on arbitrary vendor BLAS rounding.
API int v14_heads(const float*l,const float*z,int lw,int zw,int bw,const float*comp,const float*lexw,const float*lexb,const float*hw,const float*hb,float anchor,float guard,int simd,uint8_t*out,float*margin){
 if(!l||!z||!lexw||!lexb||!hw||!hb||!out||!margin||lw<1||zw<1||bw<1||lw>8192||zw>8192||bw>8192||(!comp&&zw!=bw)||!std::isfinite(guard)||guard<0)return -1;
 try{
  struct Scratch{std::vector<float>ln,zc,zn;float logits[3072];};static thread_local Scratch s;s.ln.resize(lw);s.zc.resize(bw);s.zn.resize(bw);
  auto mv=mv14_scalar;
#if !defined(V14_X86)
  if(simd==2)return -3;
#endif
#if defined(V14_X86)
  static const bool avx=v14_avx2()!=0;if(simd==2&&!avx)return -3;if(simd&&avx)mv=simd==2?mv14_packed:mv14_avx;
#endif
  norm14(l,lw,lw,s.ln.data());mv(s.ln.data(),lexw,lexb,lw,1024,s.logits+1024);
  const float* x=z;if(comp){mv(z,comp,nullptr,zw,bw,s.zc.data());x=s.zc.data();}norm14(x,bw,bw,s.zn.data());
  // Native outputs P1 and P5 contiguously into a local block.
  float h[2048];mv(s.zn.data(),hw,hb,bw,2048,h);for(int i=0;i<1024;++i){s.logits[i]=h[i];s.logits[2048+i]=h[1024+i]+anchor*h[i];}
  float mn=FLT_MAX,mx=0;for(float v:s.logits){if(!std::isfinite(v)){*margin=0;return 1;}float a=std::fabs(v);mn=std::min(mn,a);mx=std::max(mx,a);}
  *margin=mn/(1.f+mx);if(*margin<=guard)return 1;
  std::memset(out,0,640);const int planes[3]={0,1,4};for(int p=0;p<3;++p)for(int j=0;j<1024;++j)if(s.logits[p*1024+j]>=0)out[planes[p]*128+(j>>3)]|=uint8_t(1u<<(j&7));return 0;
 }catch(...){return -2;}
}
