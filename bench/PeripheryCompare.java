package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;
import static dev.shiro.motion.Anchor.N;

/**
 * Paired benchmark, no client or input API. The archived v3.1 correction
 * receives fresh 128×72 RGB only. A new trial starts every eight seconds.
 */
final class PeripheryCompare {
    private static final Controller.Decision OFF = new Controller.Decision(
        false,false,false,false,false,false,false,0,0);
    private static final int SPAN=160;
    private final Controller old=Controller.load();
    private final Drift drift=Drift.load();
    private final Anchor point=Anchor.load();
    private final byte[] last=new byte[N];
    private boolean enabled;
    private int same;

    static int mask(Controller.Decision d) {
        return (d.forward()?1:0)|(d.back()?2:0)|(d.left()?4:0)|(d.right()?8:0)|
                (d.jump()?16:0)|(d.sprint()?32:0)|(d.sneak()?64:0);
    }
    static boolean detail(byte[] rgb) {
        for(int i=3;i<N;i+=3)
            if(rgb[i]!=rgb[0] || rgb[i+1]!=rgb[1] || rgb[i+2]!=rgb[2])return true;
        return false;
    }
    private void step(int n,byte[] cur,DataOutputStream out) throws IOException {
        if(n%SPAN==0){
            old.reset();drift.clear();
            enabled=true;same=0;
        }
        long ns=System.nanoTime();
        Controller.Decision d=OFF;
        boolean duplicate=n%SPAN>0&&Arrays.equals(cur,last);
        same=duplicate?same+1:0;
        if(same>=4||!detail(cur))enabled=false;
        if(enabled){
            if(duplicate)drift.repeat();
            else d=drift.fresh(old,old.tick(cur));
        }
        long elapsed=System.nanoTime()-ns;
        if(n>0) {
            GlanceReplay.pair(point,last,cur,out);
            out.writeInt(enabled?duplicate?0:1:-1);
            out.writeInt(mask(d));
            out.writeFloat(d.yawDelta());
            out.writeFloat(d.pitchDelta());
            out.writeInt((int)Math.min(2_000_000_000,elapsed));
            out.flush();
        }
        System.arraycopy(cur,0,last,0,N);
    }
    private void stream() throws IOException {
        var input=new BufferedInputStream(System.in);
        var out=new DataOutputStream(new BufferedOutputStream(System.out));
        var cur=new byte[N];
        for(int n=0;;n++){
            int len=input.readNBytes(cur,0,N);
            if(len==0)break;
            if(len!=N)throw new EOFException();
            step(n,cur,out);
        }
        old.reset();drift.clear();point.clear();Arrays.fill(last,(byte)0);
        if(!point.cleared()||!drift.cleared())throw new AssertionError("Retained state");
    }
    public static void main(String[] args)throws Exception{new PeripheryCompare().stream();}
}
