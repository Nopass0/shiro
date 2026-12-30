package dev.shiro.motion;

import com.sun.management.ThreadMXBean;
import java.io.*;
import java.lang.management.ManagementFactory;
import java.util.Arrays;

/**
 * Test-only replay of cached recognizer outputs. No video, labels, connected
 * game, controller state or wall-time input to the policy.
 */
final class BrushView {
    private static final int N=160, WARM=3, REPS=6;
    private final Brush filter=Brush.load();
    private record Step(float[] x,float rate,Controller.Decision d,boolean fresh) {}
    private final Step[] steps;

    private BrushView(DataInputStream in) throws IOException {
        int n=in.readInt();
        if(n<2*N||n>80_000||n%N!=0)throw new IOException("Steps");
        steps=new Step[n];
        for(int i=0;i<n;i++) {
            boolean fresh=in.readBoolean();
            int k=in.readUnsignedByte();
            float dp=in.readFloat(),dy=in.readFloat(),rate=in.readFloat();
            if(k>127||(!fresh&&(k!=0||dp!=0||dy!=0)))throw new IOException("Keys or age");
            var d=new Controller.Decision((k&1)!=0,(k&2)!=0,(k&4)!=0,(k&8)!=0,(k&16)!=0,
                    (k&32)!=0,(k&64)!=0,dp,dy);
            float[] x=new float[91];
            for(int j=0;j<x.length;j++)x[j]=in.readFloat();
            steps[i]=new Step(x,rate,d,fresh);
        }
        if(in.read()!=-1)throw new IOException("Input length");
    }

    private static final class Pose {
        private final Trial t=new Trial();
        private Trial.View v(float p,float y) {
            return new Trial.View(t,t,t,Trial.Status.READY,true,p,y,0,0);
        }
        private Trial.Order state;

        Pose(float p,float y) {
            state=new Trial.Order(0,p,y);
            if(t.arm(v(p,y),0)!=Trial.Status.READY)throw new AssertionError("arm");
        }

        Trial.Order commit(Controller.Decision d,int i) {
            state=t.commit(v(state.pitch(),state.yaw()),d,i*50_000_000L+40_000_000L);
            return state;
        }
    }

    private void poses(float pitch,float yaw,DataOutputStream out) throws IOException {
        for(int j=0;j<steps.length;j+=N) {
            Pose a=new Pose(pitch,yaw),b=new Pose(pitch,yaw);
            filter.clear();
            for(int i=0;i<N;i++) {
                Step s=steps[j+i];
                var f=s.fresh ? filter.apply(s.x,s.rate,s.d) : s.d;
                var raw=a.commit(s.d,i);
                var candidate=b.commit(f,i);
                if(raw.keys()!=candidate.keys()) throw new AssertionError("Different controls");
                out.writeBoolean(f!=s.d);
                out.writeFloat(raw.pitch());out.writeFloat(raw.yaw());
                out.writeFloat(candidate.pitch());out.writeFloat(candidate.yaw());
            }
        }
    }

    private long time(ThreadMXBean source,long[] wall,long[] cpu) {
        long hits=0;
        for(int i=0;i<steps.length;i++) {
            if(i%N==0)filter.clear();
            Step s=steps[i];
            if(!s.fresh)continue;
            long thread=source.getCurrentThreadCpuTime();
            long start=System.nanoTime();
            var f=filter.apply(s.x,s.rate,s.d);
            wall[i]=System.nanoTime()-start;
            cpu[i]=source.getCurrentThreadCpuTime()-thread;
            if(f!=s.d)hits++;
        }
        return hits;
    }

    private void probe(DataOutputStream out) throws IOException {
        var mx=(ThreadMXBean) ManagementFactory.getThreadMXBean();
        if(!mx.isCurrentThreadCpuTimeSupported() || !mx.isThreadAllocatedMemorySupported())
            throw new UnsupportedOperationException("Thread clocks");
        if(!mx.isThreadCpuTimeEnabled())mx.setThreadCpuTimeEnabled(true);
        if(!mx.isThreadAllocatedMemoryEnabled())mx.setThreadAllocatedMemoryEnabled(true);
        final long[] cpu=new long[steps.length],wall=new long[steps.length];
        long hits=time(mx,wall,cpu);
        for(int j=1;j<WARM;j++)
            if(hits!=time(mx,wall,cpu))throw new AssertionError("Warmup");
        for(int r=0;r<REPS;r++) {
            long bytes=mx.getCurrentThreadAllocatedBytes();
            long count=time(mx,wall,cpu);
            bytes=mx.getCurrentThreadAllocatedBytes()-bytes;
            if(count!=hits)throw new AssertionError("Unstable decisions");
            out.writeLong(count);
            out.writeLong(bytes);
            for(int i=0;i<steps.length;i++) {
                out.writeLong(wall[i]);
                out.writeLong(cpu[i]);
            }
        }
        Arrays.fill(cpu,0);Arrays.fill(wall,0);
    }

    public static void main(String[] args) throws IOException {
        try(var in=new DataInputStream(new BufferedInputStream(System.in));
            var out=new DataOutputStream(new BufferedOutputStream(System.out))) {
            var job=new BrushView(in);
            if(args[0].equals("probe"))job.probe(out);
            else if(args[0].equals("poses")) {
                for(int i=1;i<args.length;i+=2)
                    job.poses(Float.parseFloat(args[i]),Float.parseFloat(args[i+1]),out);
            } else throw new IllegalArgumentException();
        }
    }
}
