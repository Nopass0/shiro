package dev.shiro.motion;

import java.io.*;
import static dev.shiro.motion.Anchor.*;

/** RGB in, displacements and elapsed times out. This verifier has no motion annotations. */
final class AnchorStream {
    private static void sample(Anchor a,byte[] rgb,DataOutputStream out,boolean first) throws IOException {
        long t=System.nanoTime();
        if(first)a.mark(rgb);
        a.measure(rgb);
        int elapsed=(int)Math.min(System.nanoTime()-t,2_000_000_000L);
        out.writeFloat(a.x());
        out.writeFloat(a.y());
        out.writeFloat(a.confidence());
        out.writeInt(a.confident()?1:0);
        out.writeInt(elapsed);
    }
    public static void main(String[] args) throws Exception {
        var in=new BufferedInputStream(System.in);
        var out=new DataOutputStream(new BufferedOutputStream(System.out));
        var cur=new byte[N];
        var prev=new byte[N];
        var a=Anchor.load();
        var b=Anchor.load();
        int n=0;
        while(true) {
            int k=in.readNBytes(cur,0,N);
            if(k==0)break;
            if(k!=N)throw new EOFException();
            if(n>0)sample(a,prev,out,true);
            sample(a,cur,out,n==0);
            if(n%20<17)sample(b,cur,out,n%20==0);
            out.flush();
            n++;
            var t=prev;prev=cur;cur=t;
        }
        a.clear();b.clear();
    }
}
