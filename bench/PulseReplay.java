package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;

/**
 * Isolated window replay. Receives only consecutive RGB24 frames, never labels
 * or world metadata. At a skipped tick, only the preceding image is exposed.
 */
public final class PulseReplay {
    static final int N=160, LEN=128*72*3;
    static final int[][] SCHEDULES={{1},{2},{4},{1,2,1,4,1,3,1,1,2,2,3,1,2,1,4},{5}};
    static final Controller.Decision OFF=new Controller.Decision(false,false,false,false,false,false,false,0,0);

    static int keys(Controller.Decision d) {
        return (d.forward()?1:0)|(d.back()?2:0)|(d.left()?4:0)|(d.right()?8:0)|
                (d.jump()?16:0)|(d.sprint()?32:0)|(d.sneak()?64:0);
    }

    static void write(DataOutputStream out, Controller.Decision d) throws IOException {
        out.writeByte(keys(d));
        out.writeFloat(d.pitchDelta());
        out.writeFloat(d.yawDelta());
    }

    private static boolean detail(byte[] p) {
        for (int i=3; i<p.length; i+=3) {
            if (p[i]!=p[0] || p[i+1]!=p[1] || p[i+2]!=p[2]) return true;
        }
        return false;
    }

    static void run(byte[][] rgb,int seg,int mode,Controller dense,Controller fresh,DataOutputStream out)
            throws IOException {
        int next=0, index=seg*7, shown=-1, age=-1;
        int[] steps=SCHEDULES[mode];
        boolean enabled=true,identical=true;
        fresh.reset();
        dense.reset();
        for(int i=0;i<N;i++){
            if (next==i) {
                age=shown>=0 && Arrays.equals(rgb[shown],rgb[i]) ? age+1 : 0;
                shown=i;
                next+=steps[index++%steps.length];
            } else age++;
            if (age!=0) identical=false;
            byte[] observation=rgb[shown];
            var base=dense.tick(observation);
            if (enabled && (age>=4 || !detail(observation))) {
                enabled=false; fresh.reset();
            }
            var d=(enabled&&age==0)?fresh.tick(observation):OFF;
            if (identical&&enabled&&!d.equals(base)) throw new AssertionError("different before first duplicate");
            out.writeByte(enabled?age:-1);
            write(out,base);
            write(out,d);
            if(enabled && age==0) {
                float[] motor=fresh.scores(), plan=fresh.forecast(), visual=fresh.features();
                for(int k=0;k<7;k++) out.writeFloat(motor[k]);
                for(int k=0;k<15;k++) out.writeFloat(motor[k+24]);
                for(int k=0;k<7;k++) out.writeFloat(plan[k]);
                out.writeFloat(plan[9]);
                out.writeFloat(plan[10]);
                for(int k=240;k<244;k++) out.writeFloat(visual[k]);
            } else {
                for(int k=0;k<35;k++) out.writeFloat(0);
            }
        }
    }
    public static void main(String[] args)throws Exception {
        int n=Integer.parseInt(args[0]);
        if (n<N||n>20000) throw new IllegalArgumentException("length");
        var a=Controller.load();
        var b=Controller.load();
        byte[][] batch=new byte[N][LEN];
        try (var in=new DataInputStream(new BufferedInputStream(System.in));
             var out=new DataOutputStream(new BufferedOutputStream(System.out))) {
            for(int i=0;i<n/N;i++) {
                for(byte[] f:batch) in.readFully(f);
                for(int j=0;j<SCHEDULES.length;j++)run(batch,i,j,a,b,out);
            }
            for(int i=0;i<n%N;i++)in.readFully(batch[i]);
            if(in.read()!=-1)throw new IOException("trailing frames");
        } finally { for(byte[] f:batch)Arrays.fill(f,(byte)0); }
    }
}
