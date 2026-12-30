package dev.shiro.motion;

import java.io.*;
import java.nio.ByteBuffer;
import java.util.SplittableRandom;
import static org.lwjgl.opengl.GL33.*;

/**
 * Headless EGL, owned procedural textures only. Compare the production
 * pyramid, a fused fragment program, and a cheap single bilinear fetch.
 */
public final class PackedArea {
    static final int WARM=8,TIMED=48;
    static final int[][] SIZES={{512,288},{854,480},{1280,720},{1366,768},
                                {1600,900},{1920,1080},{1920,1200},{2560,1440}};

    private static void prepare() {
        glActiveTexture(GL_TEXTURE0);
        glBindSampler(0,0);
        glBindBuffer(GL_PIXEL_PACK_BUFFER,0);
        glPixelStorei(GL_PACK_SKIP_PIXELS,0);
        glPixelStorei(GL_PACK_SKIP_ROWS,0);
        glPixelStorei(GL_PACK_ROW_LENGTH,0);
        glPixelStorei(GL_PACK_ALIGNMENT,1);
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_FRAMEBUFFER_SRGB);
        glDisable(GL_DITHER);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        glDisable(GL_STENCIL_TEST);
        glDisable(GL_CULL_FACE);
        glColorMask(true,true,true,true);
        if(glGetError()!=GL_NO_ERROR) throw new AssertionError("EGL state");
    }

    private static int source(int width,int height,int color) {
        var random=new SplittableRandom(9204251L+17L*width+height);
        var buffer=ByteBuffer.allocateDirect(width*height*4);
        for(int y=0;y<height;y++) for(int x=0;x<width;x++) {
            int noise=random.nextInt();
            int green=((x^y)&1)*255;
            int blue=(x*37+y*13)&255;
            buffer.putInt((noise&0xff0000ff)|(green<<16)|(blue<<8));
        }
        glBindTexture(GL_TEXTURE_2D,color);
        glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,width,height,0,
                     GL_RGBA,GL_UNSIGNED_BYTE,buffer.flip());
        int frame=glGenFramebuffers();
        glBindFramebuffer(GL_FRAMEBUFFER,frame);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,color,0);
        if(glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)
            throw new AssertionError("EGL source");
        glBindFramebuffer(GL_FRAMEBUFFER,0);
        return frame;
    }

    private static void scene(int s,int width,int height,int t) {
        glBindFramebuffer(GL_FRAMEBUFFER,s);
        glEnable(GL_SCISSOR_TEST);
        for(int j=0;j<3;j++) {
            glScissor(((t*31+j*71)%width),((t*11+j*57)%height),
                      2+(width/9)/(j+1),2+height/7);
            glClearColor(.30f*j,.3f+.2f*j,((j+2*t)&15)/16f,1f);
            glClear(GL_COLOR_BUFFER_BIT);
        }
        glDisable(GL_SCISSOR_TEST);
        glBindFramebuffer(GL_FRAMEBUFFER,0);
        glFinish();
    }

    private static void measure(int w,int h,DataOutputStream out)throws IOException {
        int texture=glGenTextures(),source=source(w,h,texture);
        int n=Integer.highestOneBit(Math.min(8,Math.min(w/128,h/72)));
        var current=new GamePixels();
        var controllers=new Controller[]{Controller.load(),Controller.load(),Controller.load()};
        var drift=new Drift[]{Drift.load(),Drift.load(),Drift.load()};
        out.writeInt(w);out.writeInt(h);out.writeInt(n);
        long begin=System.nanoTime();
        try(var fused=new PackedSample(n)) {
            out.writeLong(System.nanoTime()-begin);
            try(var simple=new PackedSample(1)) {
                for(int t=0;t<WARM+TIMED;t++) {
                    scene(source,w,h,t);
                    byte[][] frames=new byte[3][];
                    long[] time=new long[3];
                    for(int j=0;j<3;j++) {
                        int v=(t+j)%3;
                        long start=System.nanoTime();
                        byte[] rgb=switch(v) {
                            case 0 -> current.read(source,texture,w,h);
                            case 1 -> fused.read(texture);
                            default -> simple.read(texture);
                        };
                        time[v]=System.nanoTime()-start;
                        frames[v]=rgb.clone();
                        if(v==0) current.erase(); else if(v==1)fused.erase(); else simple.erase();
                    }
                    var result=new Controller.Decision[3];
                    for(int j=0;j<3;j++) {
                        if(glGetError()!=GL_NO_ERROR) throw new AssertionError("GL error");
                        result[j]=drift[j].fresh(controllers[j],controllers[j].tick(frames[j]));
                        out.writeLong(time[j]);
                    }
                    for(int j=1;j<3;j++) {
                        int diff=0,max=0,color=0;
                        long squared=0;
                        for(int p=0;p<frames[0].length;p++) {
                            int f=frames[0][p]&255;
                            int d=Math.abs(f-(frames[j][p]&255));
                            if(d>0)diff++;
                            max=Math.max(max,d);
                            squared+=d*d;
                            color|=f;
                        }
                        if(color==0)throw new AssertionError("blank reference");
                        out.writeInt(diff);out.writeInt(max);out.writeLong(squared);
                        out.writeInt(result[j].equals(result[0])?0:1);
                        out.writeInt(PulseReplay.keys(result[j])==PulseReplay.keys(result[0])?0:1);
                    }
                }
            }
        } finally {
            current.dispose();
            glDeleteFramebuffers(source);
            glDeleteTextures(texture);
        }
    }

    public static void main(String[] args) {
        Offscreen.exercise(()->{
            prepare();
            try(var out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(args[0])))) {
                out.writeInt(SIZES.length);
                out.writeInt(WARM);
                out.writeInt(TIMED);
                for(var wh:SIZES) {
                    measure(wh[0],wh[1],out);
                    out.flush();
                    System.out.println("Compared "+wh[0]+"x"+wh[1]);
                }
            } catch(IOException err){throw new UncheckedIOException(err);}
        });
    }
}
