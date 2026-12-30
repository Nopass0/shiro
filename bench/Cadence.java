package dev.shiro.motion;

import java.io.*;
import java.nio.file.*;
import java.util.Arrays;

/**
 * Research runner, no calls to game classes. All variants use the same original
 * released JAR as the client. Missing frames never reach either controller.
 */
public final class Cadence {
    static final int DIM=31, H=24, OUTPUT=12, TICKS=160, PIXELS=128*72*3;
    static final int[] PERIOD={1,2,4,0};
    static final int[] PATTERN={1,2,1,4,1,3,1,1,2,2,3,1,2,1,4};
    static int interval(int period,int segment,int cy) {
        return period==0 ? PATTERN[(segment*7+cy)%PATTERN.length] : period;
    }
    static int bits(Controller.Decision d) {
        return (d.forward()?1:0)|(d.back()?2:0)|(d.left()?4:0)|(d.right()?8:0)|
            (d.jump()?16:0)|(d.sprint()?32:0)|(d.sneak()?64:0);
    }
    static void write(DataOutputStream out,Controller.Decision d) throws IOException {
        out.writeInt(bits(d)); out.writeFloat(d.pitchDelta()); out.writeFloat(d.yawDelta());
    }
    static final class Expiry {
        final float[] weight=new float[(DIM+1)*H+(H+1)*OUTPUT];
        final float[] input=new float[DIM], hidden=new float[H], future=new float[OUTPUT];
        Expiry(String file) throws IOException {
            try(var in=new DataInputStream(new BufferedInputStream(Files.newInputStream(Path.of(file))))) {
                if(in.readInt()!=0x53484331) throw new IOException("header");
                for(int i=0;i<weight.length;i++) {
                    weight[i]=in.readFloat();
                    if(!Float.isFinite(weight[i])||Math.abs(weight[i])>32)
                        throw new IOException("bad weights");
                }
                if(in.read()!=-1) throw new IOException("trailing weights");
            }
        }
        void predict(Controller c) {
            float[] motor=c.scores(), plan=c.forecast();
            for(int j=0;j<7;j++) input[j]=motor[j]*.25f;
            for(int j=0;j<15;j++) input[7+j]=motor[24+j]*.2f;
            for(int j=0;j<7;j++) input[22+j]=plan[j]*.25f;
            for(int j=0;j<2;j++) input[29+j]=plan[9+j];
            for(int j=0;j<DIM;j++) input[j]=Math.max(-2.5f,Math.min(2.5f,input[j]));
            for(int i=0;i<H;i++) {
                float s=weight[H*DIM+i];
                for(int j=0;j<DIM;j++) s+=weight[DIM*i+j]*input[j];
                hidden[i]=(float)Math.tanh(s);
            }
            int at=(DIM+1)*H;
            for(int k=0;k<OUTPUT;k++) {
                float s=weight[at+H*OUTPUT+k];
                for(int j=0;j<H;j++) s+=weight[at+H*k+j]*hidden[j];
                future[k]=1f/(1f+(float)Math.exp(-s));
            }
        }
    }
    // At age > 0 only suppress events that were present on the last real frame.
    // Nothing here can create a new movement, a new jump or reverse a turn.
    static Controller.Decision expire(Controller.Decision d,int age,float[] future,
                                      float move,float leap,float turn) {
        if(age<0||age>3) throw new IllegalArgumentException("frame age");
        if(age==0) return d;
        int row=(age-1)*4;
        boolean forward=d.forward()&&future[row]>=move;
        boolean jump=d.jump()&&future[row+1]>=leap;
        float yaw=d.yawDelta();
        if(future[row+(yaw<0?2:3)]<turn) yaw=0;
        return new Controller.Decision(forward,d.back(),d.left(),d.right(),jump,
            d.sprint()&&forward,d.sneak(),d.pitchDelta(),yaw);
    }
    static void play(byte[][] frames, int index, int period,
                     Controller sync,Controller sparse,Expiry expiry,
                     DataOutputStream out,float[] cut,boolean dump) throws IOException {
        sync.reset(); sparse.reset();
        int next=0,cycle=0,seen=-1;
        Controller.Decision last=null, live=null;
        for(int t=0;t<TICKS;t++) {
            boolean fresh=t==next;
            if(fresh){
                seen=t;
                next+=interval(period,index,cycle++);
            }
            // There is no access to frames[t] on a skipped observation.
            byte[] rgb=frames[seen];
            int age=t-seen;
            long a=System.nanoTime();
            var repeated=sync.tick(rgb);
            long b=System.nanoTime();
            if(fresh) last=sparse.tick(rgb);
            long c=System.nanoTime();
            if(fresh) expiry.predict(sparse);
            var previous=fresh?last:live;
            live=expire(previous,age,expiry.future,cut[0],cut[1],cut[2]);
            long e=System.nanoTime();
            if((bits(live)&~bits(previous))!=0) throw new AssertionError("invented key");
            if(fresh && !live.equals(last)) throw new AssertionError("fresh action");
            if(period==1&&!last.equals(repeated)) throw new AssertionError("baseline");
            if(t==0&&(bits(repeated)!=0||repeated.pitchDelta()!=0||repeated.yawDelta()!=0))
                throw new AssertionError("warm start");
            out.writeInt(age);write(out,repeated);write(out,last);write(out,live);
            out.writeLong(b-a);out.writeLong(c-b);out.writeLong(e-c);
            for(int h=0;h<4;h++)out.writeFloat(age==0?0:expiry.future[(age-1)*4+h]);
            if(dump) {
                for(float v:expiry.input)out.writeFloat(v);
                for(float v:expiry.future)out.writeFloat(v);
            }
        }
    }
    public static void main(String[] args) throws Exception {
        if(args.length!=6) throw new IllegalArgumentException("weights n move jump turn dump");
        Expiry clock=new Expiry(args[0]);
        int n=Integer.parseInt(args[1]);
        if(n<160||n>20000) throw new IllegalArgumentException("count");
        float[] cut={Float.parseFloat(args[2]),Float.parseFloat(args[3]),Float.parseFloat(args[4])};
        for(float value:cut) if(!Float.isFinite(value)||value<0||value>1)
            throw new IllegalArgumentException("cut");
        boolean dump=Boolean.parseBoolean(args[5]);
        Controller sync=Controller.load(),sparse=Controller.load();
        byte[][] frames=new byte[TICKS][PIXELS];
        try(var in=new DataInputStream(new BufferedInputStream(System.in));
            var out=new DataOutputStream(new BufferedOutputStream(System.out))) {
            for(int i=0;i<n/TICKS;i++){
                for(var image:frames)in.readFully(image);
                for(int period:PERIOD)play(frames,i,period,sync,sparse,clock,out,cut,dump);
            }
            for(int i=0;i<n%TICKS;i++) in.readFully(frames[i]);
            if(in.read()!=-1) throw new IOException("trailing frames");
        } finally {
            for(var frame:frames)Arrays.fill(frame,(byte)0);
        }
    }
}
