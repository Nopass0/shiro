// Dev-only acceleration of candidate evaluation. Python is the reference.
// No history crosses a reset. Prefix states are the model's own decisions.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct Count {
    int hit=0, pred=0, actual=0;
    void add(bool a,bool b) {
        hit+=a && b;
        pred+=a; actual+=b;
    }
    float f() const {return 2.f*hit/std::max(1,pred+actual);}
};
struct Edge {
    std::vector<int> p,g;
    std::array<Count,3> counts;
    void flush() {
        for(int margin=0;margin<=2;++margin) {
            auto& c=counts[margin];
            c.pred+=p.size();c.actual+=g.size();
            size_t a=0,b=0;
            while(a<p.size() && b<g.size()){
                if(p[a]<g[b]-margin) ++a;
                else if(g[b]<p[a]-margin) ++b;
                else {++a; ++b; ++c.hit;}
            }
        }
        p.clear();g.clear();
    }
};
inline float score(float w,float j,float t,float pair,float triple,int side,int &action,float high) {
    if (t>high) { action=side; high=t; }
    if (j+t>high) { action=3+side; high=j+t; }
    if (w+t+pair>high) { action=6+side; high=w+t+pair; }
    if (w+j+t+pair+triple>high) { action=9+side; high=w+j+t+pair+triple; }
    return high;
}
}
// Base contains four other key decisions and sprint without the forward gate.
// Back precedence is stored as a separate flag in bit 7.
extern "C" void run(int n,const float* z,const std::uint16_t* base,
        const std::uint16_t* actual,const int* starts,int episodes,const float* pars,
        float* output,unsigned char* classes) {
    float w_cut=pars[0],j_cut=pars[1],t_cut=pars[2];
    float pair=pars[3],triple=pars[4],idle=pars[5],future=pars[6],pulse=pars[7];
    float key=pars[8],dk=pars[9],da=pars[10],rest=pars[11];
    std::array<Count,10> f;
    std::array<Edge,4> edge;
    int idle_total=0,idle_wrong=0;
    double macro=0;
    int edge_mask[4]={1,16,256,512};
    for(int e=0;e<episodes;++e) {
        int from=starts[e],to=e+1<episodes?starts[e+1]:n;
        Count local;
        int pp=0,gg=0;
        for(int i=from;i<to;++i) {
            // Each row holds 8 current, 8 future, 4 onset, 2 idle probabilities
            const float* v=z+22*i;
            float a[8];
            for(int t=0;t<8;++t) a[t]=v[t]+future*(v[t+8]-v[t]);
            for(int t=0;t<4;++t) {
                a[t]+=pulse*v[t+16];
                if (!(pp&edge_mask[t])) {
                    float bias=t==0?0.022f:t==1?0.012f:0.075f;
                    a[t]+=(t<2?dk:da)*(v[t+16]-rest*bias);
                }
            }
            float w=key*(a[0]-w_cut),j=1.35f*key*(a[1]-j_cut);
            float high=idle*(v[20]+future*(v[21]-v[20]));
            int action=0;
            if(j>high) {action=3;high=j;}
            if(w>high) {action=6;high=w;}
            if(w+j>high) {action=9;high=w+j;}
            for(int k=0;k<2;k++) {
                high=score(w,j,a[2+k]-t_cut,pair*(a[4+k]-.275f),triple*(a[6+k]-.22f),k+1,action,high);
            }
            classes[i]=static_cast<unsigned char>(action);
            int p=base[i]&127,g=actual[i];
            if (action>=6) {
                if(!(p&2) || !(base[i]&128)) p=(p&~2)|1;
            }
            if(action/3%2) p|=16;
            if(!(p&1) || p&64) p&=~32;
            if(action%3) p|=action%3==1?256:512;
            if(i==from) p=0;
            for(int t=0;t<7;++t) f[t].add(p&(1<<t),g&(1<<t));
            for(int y: {256,512}) {
                bool yp=p&y, yg=g&y;
                f[7].add(yp,yg);
                bool pw=yp && (p&1),gw=yg && (g&1);
                f[8].add(pw,gw);
                bool pj=pw && (p&16),gj=gw && (g&16);
                f[9].add(pj,gj);local.add(pj,gj);
            }
            int mask=1|16|256|512;
            if(!(g&mask)) {++idle_total;idle_wrong+=bool(p&mask);}
            if(i>from) for(int k=0;k<4;++k){
                if((p&edge_mask[k])&&!(pp&edge_mask[k])) edge[k].p.push_back(i);
                if((g&edge_mask[k])&&!(gg&edge_mask[k])) edge[k].g.push_back(i);
            }
            pp=p;gg=g;
        }
        for(auto& ed:edge) ed.flush();
        macro+=local.f();
    }
    for(int i=0;i<10;++i) output[i]=f[i].f();
    output[10]=float(idle_wrong)/std::max(1,idle_total);
    output[11]=macro/std::max(1,episodes);
    for(int k=0;k<4;++k) for(int m=0;m<3;++m) output[12+4*m+k]=edge[k].counts[m].f();
}
