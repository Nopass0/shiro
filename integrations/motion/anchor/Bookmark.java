package dev.shiro.motion;

import static dev.shiro.motion.Anchor.*;
import java.util.Arrays;

/**
 * RGB-only bookmark state shared by the private-world HUD and its harness.
 * No dead reckoning, no re-detection, no silent hand-off to another patch.
 */
final class Bookmark {
    static final long MILLI=1_000_000L, MAX=4_000*MILLI, GAP=225*MILLI;
    enum State { NEW, FOLLOW, WAIT, STALE, LOST, DONE }
    private final Anchor a;
    private final byte[] previous=new byte[N];
    private State state=State.NEW;
    private int same,count;
    private long start,seen,last;

    Bookmark(Anchor a) { this.a=a; }

    State state() { return state; }
    boolean ok() { return state==State.FOLLOW || state==State.WAIT || state==State.NEW; }
    boolean due(long now) { return count==0 || now-last>=20*MILLI; }

    State time(long now) {
        if(!ok()||count==0) return state;
        if(now<last || now-seen>GAP) return stop(State.STALE);
        if(now-start>=MAX || count>=80) return stop(State.DONE);
        return state;
    }
    State frame(byte[] rgb,long now) {
        time(now);
        if(!ok() || !due(now))return state;
        if(rgb==null || rgb.length!=N)return stop(State.LOST);
        last=now;
        if(count>0 && Arrays.equals(rgb,previous)) {
            if(++same>=4 || now-seen>=200*MILLI)return stop(State.STALE);
            return state=State.WAIT;
        }
        if(count==0) {
            start=now;
            a.mark(rgb);
        }
        a.measure(rgb);
        if(!a.confident()) return stop(State.LOST);
        if(count==0 && Math.hypot(a.x(),a.y())>.5) return stop(State.LOST);
        System.arraycopy(rgb,0,previous,0,N);
        seen=now;
        same=0;
        count++;
        return state=State.FOLLOW;
    }
    float x() {return state==State.FOLLOW?a.x():0;}
    float y() {return state==State.FOLLOW?a.y():0;}
    String hint() {
        if(state!=State.FOLLOW)return "Метка · жду свежий кадр";
        int x=Math.abs(x())>=1.25f?Float.compare(x(),0):0;
        int y=Math.abs(y())>=1.25f?Float.compare(y(),0):0;
        String h=x<0?"левее":x>0?"правее":"";
        String v=y<0?"выше":y>0?"ниже":"";
        String side=x==0&&y==0?"в центре":h+(x*y==0?"":" и ")+v;
        return "Метка · "+side;
    }
    State stop(State reason) {
        a.clear();
        Arrays.fill(previous,(byte)0);
        same=count=0;
        start=seen=last=0;
        return state=reason;
    }
    void clear(){ stop(State.NEW); }
    boolean cleared(){
        if(same!=0 || count!=0 || start!=0 || seen!=0 || last!=0 || !a.cleared())return false;
        for(byte b:previous) if(b!=0)return false;
        return true;
    }
}
