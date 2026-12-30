package dev.shiro.motion;

import java.io.*;
import static dev.shiro.motion.Anchor.*;

/**
 * Stream on standard input. A new segment begins every 20 samples.
 * The model sees neither the action traces nor the future.
 */
final class GlanceReplay {
    static final int STEPS=17;
    static void append(DataOutputStream out,float x,float y,float score,int state,long ns)throws IOException {
        out.writeFloat(x);out.writeFloat(y);
        out.writeFloat(score);out.writeInt(state);
        out.writeInt((int)Math.min(2_000_000_000,ns));
    }
    static void pair(Anchor a,byte[] prev,byte[] cur,DataOutputStream out) throws IOException {
        long start=System.nanoTime();
        a.mark(prev);a.measure(prev);boolean ok=a.confident();
        a.measure(cur);
        append(out,a.x(),a.y(),a.confidence(),ok&&a.confident()?1:0,System.nanoTime()-start);
    }
    public static void main(String[] args)throws Exception {
        var in=new BufferedInputStream(System.in);
        var out=new DataOutputStream(new BufferedOutputStream(System.out));
        var cur=new byte[N];var prev=new byte[N];
        var before=new Glance(Anchor.load(),false);
        var after=new Glance(Anchor.load(),true);
        var fresh=Anchor.load();
        var variants=new Glance[]{before,after};
        int n=0;
        while(true) {
            int k=in.readNBytes(cur,0,N);
            if(k==0)break;
            if(k!=N)throw new EOFException();
            if(n>0)pair(fresh,prev,cur,out);
            if(n%20<STEPS)for(Glance a:variants) {
                if(n%20==0)a.mark();
                long start=System.nanoTime();
                int state=a.step(cur,(n%20)*Glance.STEP);
                append(out,a.x(),a.y(),0,state,System.nanoTime()-start);
            }
            out.flush();n++;
            var t=prev;prev=cur;cur=t;
        }
        for(Glance a:variants){a.mark();if(!a.cleared())throw new IllegalStateException("Residual image");}
        fresh.clear();
    }
}
