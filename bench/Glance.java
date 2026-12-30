package dev.shiro.motion;

import static dev.shiro.motion.Anchor.*;
import java.util.Arrays;

/**
 * Standalone recovery probe. Same Anchor weights and same local search.
 * Neither the renderer nor a client, annotation or mouse API can be queried.
 * One fresh observation may be skipped with no hint. That never changes the reference.
 */
final class Glance {
    static final int BEGIN=0,HIT=1,WAIT=2,LOST=3,RETURN=4,STALE=5;
    static final long STEP=50_000_000L,GAP=225_000_000L;
    private final Anchor a;
    private final byte[] ref=new byte[N],prior=new byte[N];
    private final boolean recover;
    private long started,last,seen;
    private int state=BEGIN,skips;
    private float x,y;
    Glance(Anchor a,boolean recover){ this.a=a;this.recover=recover; }
    float x(){return valid()?x:0;}
    float y(){return valid()?y:0;}
    boolean valid(){return state==HIT||state==RETURN;}
    int state(){return state;}
    private int reset(int reason) {
        a.clear();Arrays.fill(ref,(byte)0);Arrays.fill(prior,(byte)0);
        skips=0;x=y=0;started=seen=last=0;
        return state=reason;
    }
    void mark(){reset(BEGIN);}
    boolean cleared(){
        if(skips!=0||x!=0||y!=0||started!=0||last!=0||seen!=0||!a.cleared())return false;
        for(byte v:ref)if(v!=0)return false;
        for(byte v:prior)if(v!=0)return false;
        return true;
    }
    private static int lum(byte[] a,int p) {
        return (2*(a[p]&255)+5*(a[p+1]&255)+(a[p+2]&255)+4)>>3;
    }
    private static int interpolate(byte[] cur,int p,int dx,int dy) {
        int u=(64-dx)*smoothed(cur,p)+dx*smoothed(cur,p+3);
        int v=(64-dx)*smoothed(cur,p+3*W)+dx*smoothed(cur,p+3*W+3);
        return ((64-dy)*u+dy*v+2048)>>12;
    }
    private static int smoothed(byte[] a,int p) {
        return (4*lum(a,p)+lum(a,p+3)+lum(a,p-3)+lum(a,p+W*3)+lum(a,p-W*3)+4)>>3;
    }
    // Challenge an apparent match on pixels excluded from the 9-pixel template.
    // A scene cut or a near-identical fragment elsewhere must not pass because
    // the central tile matches. Use separate bounds for the four outer strips.
    private boolean intact(byte[] cur) {
        int x=(int)Math.floor(a.x()),y=(int)Math.floor(a.y());
        int delta=3*(x+W*y);
        int dx=Math.round(64*(a.x()-x)),dy=Math.round(64*(a.y()-y));
        int good=0,outer=0,count=0;
        int energy=0;
        for(int j=-7;j<=7;j+=2)for(int i=-7;i<=7;i+=2) {
            int p=3*((CY+j)*W+CX+i);
            energy+=Math.abs(smoothed(ref,p)-interpolate(cur,p+delta,dx,dy));
        }
        double tolerance=Math.min(38,6+energy/64.*3.8);
        for(int side=0;side<4;side++) {
            int error=0,sum=0,var=0,n=0;
            for(int j=-15;j<=15;j+=3) for(int r=15;r<=18;r+=3) {
                int sign=side<2?1:-1;
                int ox=(side%2==0?r*sign:j),oy=(side%2==0?j:r*sign);
                int p=3*((CY+oy)*W+CX+ox);
                int v=smoothed(ref,p),w=interpolate(cur,p+delta,dx,dy);
                sum+=v;var+=v*v;n++;error+=Math.abs(v-w);
            }
            double spread=Math.sqrt(Math.max(0,(n*var-sum*sum)/(double)(n*n)));
            if(error<=n*(9+.67*spread))good++;
            outer+=error;count+=n;
        }
        return (good>=3 || outer<=count*9) && outer<=count*tolerance;
    }
    int step(byte[] rgb,long now) {
        if(state==LOST||state==STALE)return state;
        if(state!=BEGIN&&(now<=last||now-seen>GAP||now-started>950_000_000L))return reset(STALE);
        if(rgb==null||rgb.length!=N)return reset(STALE);
        if(state==BEGIN) {
            started=now;
            a.mark(rgb);
            System.arraycopy(rgb,0,ref,0,N);
        } else if(Arrays.equals(rgb,prior)) {
            if(now-seen>=200_000_000L || skips>0)return reset(STALE);
            last=now;
            return state=WAIT;
        }
        last=seen=now;
        System.arraycopy(rgb,0,prior,0,N);
        a.measure(rgb);
        if(a.confident()) {
            if(state==BEGIN && Math.hypot(a.x(),a.y())>.5)return reset(LOST);
            if (recover && state!=BEGIN && !intact(rgb)) {
                if(skips>0)return reset(LOST);
                skips++;return state=WAIT;
            }
            if(skips>0 && (a.confidence()<.97f||Math.hypot(a.x()-x,a.y()-y)>15.0))return reset(LOST);
            state=skips>0?RETURN:HIT;
            skips=0;x=a.x();y=a.y();
            return state;
        }
        if(state==BEGIN || !recover || skips>0)return reset(LOST);
        skips++;
        return state=WAIT;
    }
}
