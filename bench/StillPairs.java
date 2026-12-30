package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;
import java.util.SplittableRandom;

/**
 * Scene refresh labels are exclusively produced by the synthetic source.
 * The descriptor always sees only the pair of actual displayed images.
 */
public final class StillPairs {
    static final int CLEAN=0,DOT=1,BAR=2,WORDS=3,NOISE=4,STEP=5,CHAT=6;
    static final int HELD=7,TEAM=7,SHIFT=8,PULSE=9,OFFSETS=10,MODES=11;
    static final int N=160;
    static final int W=Delta.W,H=Delta.H;
    private static int clip(int x){return Math.max(0,Math.min(255,x));}
    private static void dot(byte[] rgb,int x,int y,int c) {
        if(x<0||x>=W||y<0||y>=H)return;
        int p=3*(W*y+x);
        rgb[p]=(byte)(c>>>16);rgb[p+1]=(byte)(c>>>8);rgb[p+2]=(byte)c;
    }
    private static void rect(byte[] rgb,int x,int y,int w,int h,int c) {
        for(int i=0;i<h;i++)for(int j=0;j<w;j++)dot(rgb,x+j,y+i,c);
    }

    static void paint(byte[] dst,byte[] image,int mode,long seed,int t) {
        System.arraycopy(image,0,dst,0,image.length);
        var conf=new SplittableRandom(seed);
        int x=conf.nextInt(4,70),y=conf.nextInt(4,64);
        var rnd=new SplittableRandom(seed+t*83L);
        switch(mode) {
            case CLEAN -> {}
            case DOT -> {
                int side=conf.nextInt(2,6);
                rect(dst,x+t%11,y,side,side,(t&1)==0?0xeb9f45:0x864bee);
            }
            case BAR -> {
                int bottom=conf.nextBoolean()?H-6:2;
                int wx=conf.nextInt(30,92);
                rect(dst,6,bottom,wx,3,0x202335);
                rect(dst,6,bottom,(t*3)%wx,3,0x88ecf4);
            }
            case WORDS, CHAT -> {
                int w=conf.nextInt(24,97),h=conf.nextInt(4,11);
                int at=conf.nextBoolean()?W-w-3:3;
                int baseline=conf.nextBoolean()?H-h-3:3;
                rect(dst,at,baseline,w,h,0x242938);
                for(int j=1;j<w-1;j++)for(int i=1;i<h-1;i++)
                    if(rnd.nextBoolean()) dot(dst,at+j,baseline+i,0xf4ecc2);
                if(mode==CHAT)for(int p=0;p<dst.length;p++)
                    dst[p]=(byte)clip((dst[p]&255)+rnd.nextInt(-2,3));
            }
            case NOISE -> {
                int range=conf.nextInt(1,4);
                for(int p=0;p<dst.length;p++)
                    dst[p]=(byte)clip((dst[p]&255)+rnd.nextInt(-range,range+1));
            }
            case STEP -> {
                int q=conf.nextBoolean()?4:8;
                int d=t%q;
                for(int p=0;p<dst.length;p++)
                    dst[p]=(byte)clip((((dst[p]&255)+d)/q)*q);
            }
            case TEAM -> {
                int wx=conf.nextInt(15,40);
                for(int line=0;line<3;line++) {
                    int at=4+line*9;
                    rect(dst,W-wx-2,at,wx,8,0x222222);
                    for(int j=0;j<wx-2;j++)for(int k=1;k<7;k++)
                        if(rnd.nextInt(5)<2)dot(dst,W-wx+j,at+k,0xf1f2e9);
                }
            }
            case SHIFT -> {
                for(int k=0;k<2;k++){
                    int at=k==0?H-9:6;
                    for(int j=0;j<12;j++)
                        rect(dst,13+8*j,at,6,3,(j+t)%5==0?0xe2ac41:0x4166b1);
                }
                for(int p=0;p<dst.length;p+=3){
                    int d=rnd.nextInt(-2,3);
                    for(int k=0;k<3;k++)dst[p+k]=(byte)clip((dst[p+k]&255)+d);
                }
            }
            case PULSE -> {
                int d=(t&1)==0?1:-1;
                for(int p=0;p<dst.length;p++)dst[p]=(byte)clip((dst[p]&255)+d);
                rect(dst,60,35,9,1,0xffffff);
                rect(dst,64,31,1,9,0xffffff);
            }
            case OFFSETS -> {
                for(int i=0;i<H;i+=4)for(int j=0;j<W;j+=4){
                    int d=rnd.nextInt(-2,3);
                    for(int dy=0;dy<4;dy++)for(int dx=0;dx<4;dx++)for(int k=0;k<3;k++){
                        int index=3*((i+dy)*W+j+dx)+k;
                        dst[index]=(byte)clip((dst[index]&255)+d);
                    }
                }
            }
            default -> throw new IllegalArgumentException("variant");
        }
    }

    /** Yield one live, one paired held image, and a clean control per tick. */
    static void collect(byte[][] source,int segment,long seed,DataOutputStream out) throws IOException {
        Delta delta=new Delta();
        byte[] a=new byte[Delta.BYTES],b=a.clone();
        var rng=new SplittableRandom(seed+segment*6547);
        for(int i=1;i<N;i++) {
            int j=Math.max(0,i-1-rng.nextInt(4)), mode=rng.nextInt(1,HELD);
            long overlay=rng.nextLong();
            boolean unique=!Arrays.equals(source[i],source[j]);
            for(int condition=0;condition<3;condition++){
                int fault=condition==0?CLEAN:mode;
                int previous=condition==0?i-1:j;
                // The retained anchor can predate the most recent display update.
                paint(a,source[previous],fault,overlay,previous);
                paint(b,source[condition==2?previous:i],fault,overlay,i);
                boolean fresh=condition==0 ? !Arrays.equals(source[i],source[i-1]):unique&&condition==1;
                out.writeByte(fault);
                out.writeByte(fresh?1:0);
                // Use current minus anchor, in the same order as Still.observed().
                out.writeByte(delta.compare(b,a)?1:0);
                for(float v:delta.x)out.writeFloat(v);
            }
        }
        Arrays.fill(a,(byte)0);Arrays.fill(b,(byte)0);delta.clear();
    }

    public static void main(String[] args) throws Exception {
        int frames=Integer.parseInt(args[0]);
        long seed=Long.parseLong(args[1]);
        if(frames<N||frames>20000)throw new IllegalArgumentException("length");
        byte[][] source=new byte[N][Delta.BYTES];
        try (var in=new DataInputStream(new BufferedInputStream(System.in));
             var out=new DataOutputStream(new BufferedOutputStream(System.out))) {
            for(int j=0;j<frames/N;j++){
                for(var image:source)in.readFully(image);
                collect(source,j,seed,out);
            }
            for(int t=0;t<frames%N;t++)in.readFully(source[t]);
            if(in.read()!=-1)throw new IOException("trailing video");
        }finally{for(var image:source)Arrays.fill(image,(byte)0);}
    }
}
