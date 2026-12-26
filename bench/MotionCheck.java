package dev.shiro.motion;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.lang.management.ManagementFactory;
import java.lang.management.ThreadMXBean;

/** Offline parity and latency test only. No game runtime or input injection. */
public final class MotionCheck {
    private static long sample(long[] t, double q) {
        return t[(int)(q*(t.length-1))];
    }
    private static void print(long[] t, int warmup, int count, String name) {
        Arrays.sort(t);
        System.out.printf(java.util.Locale.ROOT,
            "%s %d %d %d %d %d %d %d %d%n",name,warmup,count,
            sample(t,.5),sample(t,.95),sample(t,.99),sample(t,.999),
            sample(t,1),Arrays.stream(t).filter(v->v>=50_000_000).count());
    }
    private static int code(Controller.Decision d) {
        return (d.forward()?1:0)|(d.back()?2:0)|(d.left()?4:0)|(d.right()?8:0)
                |(d.jump()?16:0)|(d.sprint()?32:0)|(d.sneak()?64:0);
    }
    private static DataInputStream open(Path file) throws IOException {
        return new DataInputStream(new BufferedInputStream(Files.newInputStream(file), 131072));
    }
    private static void play(Controller net, Path path, int n, byte[] buf, boolean rgb,
                              int warmup, DataOutputStream out) throws IOException {
        long[] times=new long[n], cpu=new long[n];
        ThreadMXBean mx=ManagementFactory.getThreadMXBean();
        if(!mx.isCurrentThreadCpuTimeSupported())throw new UnsupportedOperationException("no CPU clock");
        mx.setThreadCpuTimeEnabled(true);
        for(int j=0;j<warmup;j+=n)try(DataInputStream stream=open(path)){
            net.reset();
            for(int i=j;i<Math.min(j+n,warmup);i++) {
                stream.readFully(buf);
                if(rgb)net.tick(buf); else net.tick420(buf);
            }
        }
        net.reset();
        try(DataInputStream stream=open(path)) {
        for(int i=0;i<n;i++) {
            stream.readFully(buf);
            long threadStart=mx.getCurrentThreadCpuTime();
            long start=System.nanoTime();
            Controller.Decision d=rgb ? net.tick(buf):net.tick420(buf);
            times[i]=System.nanoTime()-start;
            cpu[i]=mx.getCurrentThreadCpuTime()-threadStart;
            for(float x:net.scores())out.writeFloat(x);
            for(float x:net.forecast())out.writeFloat(x);
            out.writeFloat(code(d));
            out.writeFloat(d.pitchDelta());
            out.writeFloat(d.yawDelta());
        }
        }
        System.out.println("first "+times[0]);
        print(times,warmup,n,rgb?"rgb":"yuv");
        print(cpu,warmup,n,"cpu");
    }
    public static void main(String[] args) throws Exception {
        boolean rgb=args[0].equals("rgb");
        int block=rgb?128*72*3:3456;
        int warmup=Integer.parseInt(args[1]);
        Path file=Path.of(args[2]);
        long bytes=Files.size(file);
        if (bytes%block!=0||bytes<block||bytes/block>8000)throw new IOException("size");
        if(warmup<0||warmup>40000)throw new IllegalArgumentException("warmup");
        byte[] frame=new byte[block];
        long start=System.nanoTime();
        Controller net=Controller.load();
        System.out.println("load "+(System.nanoTime()-start));
        try(DataOutputStream out=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(Path.of(args[3]))))) {
            play(net,file,(int)(bytes/block),frame,rgb,warmup,out);
        }
        if(rgb) {
            net.reset();
            boolean bad=false;
            try {net.tick(new byte[0]);}
            catch(IllegalArgumentException e){bad=true;}
            if(!bad || code(net.tick(frame))!=0)throw new IllegalStateException("cold start");
        }
    }
}
