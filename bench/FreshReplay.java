package dev.shiro.motion;

import java.io.*;
import java.nio.ByteBuffer;
import java.util.Arrays;
import static org.lwjgl.opengl.GL30.*;

/**
 * Replays RGB24 on a real offscreen texture through both packaged sources.
 * Input contains no ground truth or telemetry. Outputs commands before Trial.
 */
public final class FreshReplay {
    static final int W=128,H=72,N=160;
    static final int[][] PATTERNS={
        {1},{1,1,1,2},{1,2},{2},{2,3},{3},{4},{5},{1,2,1,4,1,3,1,1,2,2,3,1,2,1,4}
    };
    static final long TICK=50_000_000L;
    static final Controller.Decision IDLE=FreshMotion.Capture.RELEASE;

    static int keys(Controller.Decision d) {
        return (d.forward()?1:0)|(d.back()?2:0)|(d.left()?4:0)|(d.right()?8:0)|
                (d.jump()?16:0)|(d.sprint()?32:0)|(d.sneak()?64:0);
    }

    static void write(DataOutputStream out,Controller.Decision d) throws IOException {
        out.writeInt(keys(d));out.writeFloat(d.pitchDelta());out.writeFloat(d.yawDelta());
    }

    static final class Surface implements AutoCloseable {
        final int texture=glGenTextures(),fb=glGenFramebuffers();
        final ByteBuffer rgba=ByteBuffer.allocateDirect(W*H*4);
        final Offscreen.Client client=new Offscreen.Client(fb,texture,W,H);
        final ShiroMotion.Local old=new ShiroMotion.Local();
        final FreshMotion.Capture fresh=new FreshMotion.Capture(()->this.at);
        long at;

        Surface(){
            glBindTexture(GL_TEXTURE_2D,texture);
            glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,W,H,0,GL_RGBA,GL_UNSIGNED_BYTE,0L);
            glBindFramebuffer(GL_FRAMEBUFFER,fb);
            glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,texture,0);
            if(glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)
                throw new AssertionError("FBO");
            glBindFramebuffer(GL_FRAMEBUFFER,0);
            old.initialize();fresh.initialize();
        }

        void upload(byte[] data) {
            rgba.clear();
            for(int y=H-1;y>=0;y--) {
                int p=W*3*y;
                for(int x=0;x<W;x++)
                    rgba.put(data[p++]).put(data[p++]).put(data[p++]).put((byte)255);
            }
            glBindTexture(GL_TEXTURE_2D,texture);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,W,H,GL_RGBA,GL_UNSIGNED_BYTE,rgba.flip());
            glFinish();
            if(glGetError()!=GL_NO_ERROR) throw new AssertionError("upload");
        }

        void run(byte[][] frames, int segment, int kind, DataOutputStream out) throws IOException {
            int[] pattern=PATTERNS[kind];
            int next=0,cycle=segment*7,shown=-1,same=-1;
            boolean live=true,base=true,identical=true;
            for(int t=0;t<N;t++) {
                at=t*TICK;
                if(t==next) {
                    same=shown>=0&&Arrays.equals(frames[t],frames[shown])?same+1:0;
                    shown=t;
                    upload(frames[t]);
                    next+=pattern[cycle++%pattern.length];
                } else same++;
                if(same>0) identical=false;
                boolean first=(segment+t+kind)%2==0;
                long a=System.nanoTime();
                var one=first?(base?old.next(client):null):(live?fresh.next(client):null);
                long b=System.nanoTime();
                var two=first?(live?fresh.next(client):null):(base?old.next(client):null);
                long c=System.nanoTime();
                var left=first?one:two;
                var right=first?two:one;
                if(left==null && base) {old.clear();base=false;}
                if(right==null && live) {fresh.clear();live=false;}
                if(same>=4 && live) throw new AssertionError("failed cancellation");
                if(left==null) left=IDLE;
                if(right==null) right=IDLE;
                if((identical && !left.equals(right)) || (same>0 && !right.equals(IDLE)))
                    throw new AssertionError("duplicate command");
                if(t==0 && (!left.equals(IDLE)||!right.equals(IDLE)))
                    throw new AssertionError("cold start");
                out.writeInt(same);out.writeInt((base?1:0)+(live?2:0));
                write(out,left);write(out,right);
                out.writeLong(first?b-a:c-b);
                out.writeLong(first?c-b:b-a);
            }
            old.clear();fresh.clear();
            if(!fresh.cleared()||glGetError()!=GL_NO_ERROR) throw new AssertionError("cleanup");
        }

        @Override public void close() {
            old.clear();fresh.clear();
            glDeleteFramebuffers(fb);glDeleteTextures(texture);
        }
    }

    public static void main(String[] argv) {
        if(argv.length!=2)throw new IllegalArgumentException("frames output");
        int n=Integer.parseInt(argv[0]);
        if(n<N||n>20000)throw new IllegalArgumentException("length");
        Offscreen.exercise(()->{
            byte[][] batch=new byte[N][W*H*3];
            try(var in=new DataInputStream(new BufferedInputStream(System.in));
                var out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(argv[1])));
                var surface=new Surface()) {
                for(int i=0;i<n/N;i++){
                    for(byte[] f:batch) in.readFully(f);
                    for(int j=0;j<PATTERNS.length;j++) surface.run(batch,i,j,out);
                }
                for(int i=0;i<n%N;i++)in.readFully(batch[i]);
                if(in.read()!=-1)throw new IOException("trailing frames");
            } catch(IOException failure){ throw new UncheckedIOException(failure); }
            finally { for(byte[] f:batch)Arrays.fill(f,(byte)0); }
        });
    }
}
