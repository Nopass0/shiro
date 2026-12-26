// Deterministic video-only CPU features. No game process, memory or API here.
// Build with the command in bench.train_motion. Portable scalar fallback.
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstring>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace motion {
using byte=std::uint8_t;
constexpr int W=64,H=36,N=W*H,S=N*3/2,R=4,D=24*10+4;
inline int sad(const byte *a, const byte *b) {
#if defined(__SSE2__)
    __m128i accum=_mm_setzero_si128();
    for (int i=0;i<6;i++) {
        const auto u=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a+W*i));
        const auto v=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b+W*i));
        accum=_mm_add_epi32(accum,_mm_sad_epu8(u,v));
    }
    return _mm_cvtsi128_si32(accum);
#else
    int total=0;
    for (int y=0;y<6;y++) for (int x=0;x<8;x++) total+=std::abs(a[y*W+x]-b[y*W+x]);
    return total;
#endif
}
inline float sub(int a,int b,int c) {
    return std::clamp((a-c)*0.5f/std::max(1,a+c-2*b),-0.5f,0.5f);
}
void features(const byte *a, const byte *b, float *out) {
    float mx=0,my=0,total=0,act=0;
    // Crop margins and avoid the hotbar. 24 independent displacements.
    for (int j=0;j<4;j++) for (int i=0;i<6;i++){
        int x=4+9*i,y=4+7*j,p=y*W+x;
        int lum=0,u=0,v=0,edge_x=0,edge_y=0;
        for (int yy=0;yy<6;yy++) {
            int pos=p+yy*W;
            for (int xx=0;xx<8;xx++) {
                int k=pos+xx;
                lum+=a[k];
                edge_x+=std::abs(a[k]-a[k-1]);
                edge_y+=std::abs(a[k]-a[k-W]);
            }
        }
        for(int z=0;z<3;z++)for(int xx=0;xx<4;xx++) {
            int k=N+(y/2+z)*32+x/2+xx;
            u+=a[k];v+=a[k+N/4];
        }
        *out++=(lum-48*116)/3072.f;
        *out++=(u-128*12)/360.f;
        *out++=(v-128*12)/360.f;
        *out++=(edge_x-480)/768.f;
        *out++=(edge_y-480)/768.f;
        // Penalize ambiguous long jumps on flat or repetitive textures.
        int grid[9][9],bx=0,by=0,score=100000;
        for(int dy=-R;dy<=R;dy++)for(int dx=-R;dx<=R;dx++){
            int s=sad(a+p,b+p+dy*W+dx);
            grid[dy+R][dx+R]=s;
            s+=3*(dx*dx+dy*dy);
            if(s<score){score=s;bx=dx;by=dy;}
        }
        const int gx=bx+R,gy=by+R;
        int curr=grid[gy][gx],zero=grid[R][R];
        float dx=bx,dy=by;
        if(std::abs(bx)<R)dx+=sub(grid[gy][gx-1],curr,grid[gy][gx+1]);
        if(std::abs(by)<R)dy+=sub(grid[gy-1][gx],curr,grid[gy+1][gx]);
        if(zero<24){dx=0;dy=0;}
        float conf=std::max(0.f,(zero-curr)/(zero+65.f));
        *out++=dx*0.5f; *out++=dy*0.5f;
        *out++=conf;
        *out++=std::min(3.f,zero/784.f);
        *out++=std::min(3.f,curr/784.f);
        mx+=dx*conf;my+=dy*conf;total+=conf;act+=zero;
    }
    *out++=mx/(total+0.5f); *out++=my/(total+0.5f);
    *out++=total/12.f; *out=std::min(4.f,act/18000.f);
}
} // namespace motion

extern "C" int shiro_motion(const std::uint8_t* frames, int count, float* dest) {
    using namespace motion;
    if(!frames||!dest||count<=0||count>20000)return -1;
    for(int i=0;i<count;i++){
        features(frames+i*S,frames+std::max(0,i-1)*S,dest+i*D);
    }
    return D;
}
