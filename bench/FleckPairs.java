package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;
import java.util.SplittableRandom;

/** Extra refresh training scenes, separate from the closed-loop map UI and replay fixtures. */
public final class FleckPairs {
    private static final int W=Delta.W,H=Delta.H,N=StillPairs.N;
    static void pixel(byte[] p,int x,int y,int c) {
        if(x>=0&&x<W&&y>=0&&y<H) {
            int j=(y*W+x)*3;
            p[j]=(byte)(c>>>16);p[j+1]=(byte)(c>>>8);p[j+2]=(byte)c;
        }
    }
    static int ink(SplittableRandom r) {
        int hue=r.nextInt(1<<24);
        return (r.nextInt(3)==0?0xc0c0c0:0)|hue;
    }
    static void flecks(byte[] p,SplittableRandom r,int t) {
        // All trajectories and colours are generated independently of the actor.
        int dots=r.nextInt(2,32);
        for(int k=0;k<dots;k++) {
            int x=Math.floorMod(r.nextInt(W)+t*r.nextInt(-4,5),W);
            int y=Math.floorMod(r.nextInt(H)+t*r.nextInt(-4,5),H);
            int c=ink(r), size=r.nextInt(1,4);
            for(int j=0;j<size;j++)pixel(p,x+j,y+j/2,c);
        }
    }
    static void strip(byte[] p,SplittableRandom r,int t) {
        int x=r.nextInt(5,W-25), y=r.nextBoolean()?r.nextInt(2,10):r.nextInt(H-16,H-8);
        int w=r.nextInt(5,24), h=r.nextInt(3,9), dark=r.nextInt(1<<24)&0x7f7f7f, light=ink(r);
        var style=new SplittableRandom(r.nextLong()+t*97L);
        int density=r.nextInt(1,6);
        for(int j=0;j<h;j++)for(int i=0;i<w;i++){
            boolean lit=style.nextInt(7)<density;
            pixel(p,x+i,y+j,lit?light:dark);
        }
    }
    static void sweep(byte[] p,SplittableRandom r,int t) {
        int x=r.nextInt(12,W-12),y=r.nextInt(12,H-12);
        int radius=r.nextInt(3,12),fill=r.nextInt(1<<24),tip=ink(r);
        double angle=r.nextDouble(6.28)+t*r.nextDouble(.075,1.3);
        for(int i=-radius;i<=radius;i++)for(int j=-radius;j<=radius;j++)
            if(i*i+j*j<=radius*radius)pixel(p,x+i,y+j,fill);
        for(int k=0;k<radius;k++)
            pixel(p,x+(int)Math.round(k*StrictMath.cos(angle)),y+(int)Math.round(k*StrictMath.sin(angle)),tip);
    }
    static void pan(byte[] p,SplittableRandom r,int t) {
        int k=r.nextInt(2,5);
        for(int i=0;i<k;i++) strip(p,r,t);
    }
    static void paint(byte[] p,byte[] img,int mode,long seed,int t) {
        System.arraycopy(img,0,p,0,img.length);
        var r=new SplittableRandom(seed);
        switch(mode) {
            case 0 -> {}
            case 1 -> flecks(p,r,t);
            case 2 -> sweep(p,r,t);
            case 3 -> strip(p,r,t);
            case 4 -> pan(p,r,t);
            case 5 -> {
                flecks(p,r,t);
                pan(p,r,t);
                if(r.nextBoolean())sweep(p,r,t);
            }
            case 6 -> {
                if(r.nextBoolean())pan(p,r,t);else flecks(p,r,t);
                int range=r.nextInt(1,4);
                var noise=new SplittableRandom(seed+7919L*t);
                int shared=r.nextBoolean()?3:1;
                for(int j=0;j<p.length;j+=shared) {
                    int shift=noise.nextInt(-range,range+1);
                    for(int k=0;k<shared;k++)
                        p[j+k]=(byte)Math.min(255,Math.max(0,(p[j+k]&255)+shift));
                }
            }
            default -> throw new IllegalArgumentException("unknown mode");
        }
    }
    static void collect(byte[][] images,int segment,long seed,DataOutputStream out)throws IOException {
        Delta delta=new Delta();
        byte[] a=new byte[Delta.BYTES],b=a.clone();
        var rng=new SplittableRandom(seed+segment*33569L);
        for(int i=1;i<N;i++) {
            int j=Math.max(0,i-rng.nextInt(1,5)), family=rng.nextInt(1,7);
            long base=rng.nextLong();
            // One lagged baseline (not repeated adjacent control), one counterfactual pair.
            for(int arm=0;arm<3;arm++) {
                int mode=arm==0?0:family;
                byte[] source=images[arm==2?j:i];
                paint(a,images[j],mode,base,j);
                paint(b,source,mode,base,i);
                boolean fresh=!Arrays.equals(source,images[j]);
                out.writeByte(mode);
                out.writeBoolean(fresh);
                out.writeBoolean(delta.compare(b,a));
                for(float value:delta.x)out.writeFloat(value);
            }
        }
        Arrays.fill(a,(byte)0);Arrays.fill(b,(byte)0);delta.clear();
    }
    public static void main(String[] args)throws Exception {
        int n=Integer.parseInt(args[0]);long seed=Long.parseLong(args[1]);
        if(n<N||n>20000)throw new IllegalArgumentException("length");
        byte[][] images=new byte[N][Delta.BYTES];
        try(var in=new DataInputStream(new BufferedInputStream(System.in));var out=new DataOutputStream(new BufferedOutputStream(System.out))) {
            for(int s=0;s<n/N;s++){
                for(byte[] image:images)in.readFully(image);
                collect(images,s,seed,out);
            }
            for(int t=0;t<n%N;t++)in.readFully(images[t]);
            if(in.read()!=-1)throw new IOException("trailing frames");
        }finally{for(byte[] row:images)Arrays.fill(row,(byte)0);}
    }
}
