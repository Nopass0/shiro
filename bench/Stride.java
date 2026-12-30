package dev.shiro.motion;

import java.io.*;
import java.nio.file.*;
import java.util.Arrays;
import java.util.function.LongSupplier;
import static dev.shiro.motion.MotionCourse.*;

/**
 * A sparse-observation policy for the gated simulator. It can only replace
 * accepted movement decisions. No read/write access to World or ground flags.
 */
final class Stride {
    static final int INPUT=88, FIRST=56, SECOND=24, HEAD=3;
    static final int SIZE=(INPUT+1)*FIRST+(FIRST+1)*SECOND+(SECOND+1)*HEAD;
    static final int MAGIC=0x53545231;
    static final class Net {
        final float[] p=new float[SIZE];
        Net(Path source) throws IOException {
            if(Files.size(source)!=4L+4L*p.length)throw new IOException("incorrect weight size");
            try(var in=new DataInputStream(new BufferedInputStream(Files.newInputStream(source)))){
                if(in.readInt()!=MAGIC)throw new IOException("unknown network");
                for(int i=0;i<p.length;i++){
                    float value=in.readFloat();
                    if(!Float.isFinite(value)||Math.abs(value)>50)throw new IOException("invalid weight");
                    p[i]=value;
                }
            }
        }
        int layer(int at,float[] x,float[] output,boolean linear) {
            final int bias=at+x.length*output.length;
            for(int i=0;i<output.length;i++){
                float value=p[bias+i];
                for(float input:x)value+=input*p[at++];
                output[i]=linear?value:Math.max(0,value);
            }
            return bias+output.length;
        }
        void forward(float[] input,float[] h1,float[] h2,float[] output) {
            int n=layer(0,input,h1,false);
            n=layer(n,h1,h2,false);
            if(layer(n,h2,output,true)!=SIZE)throw new IllegalStateException("width");
        }
    }

    final CoursePace pace;
    final Net net;
    final float[] x=new float[INPUT], h1=new float[FIRST],h2=new float[SECOND],out=new float[HEAD];
    int tick,previous,lastJump,previousDelay;
    float previousTurn,previousPitch,density;
    boolean sparse,eligible;
    Stride(CourseBrain.Net base,Net net,LongSupplier time) {
        pace=new CoursePace(base,time,3);
        this.net=net;
    }
    void clear() {
        pace.clear();
        tick=previous=lastJump=previousDelay=0;
        previousTurn=previousPitch=density=0;
        sparse=eligible=false;
        Arrays.fill(x,0);Arrays.fill(h1,0);Arrays.fill(h2,0);Arrays.fill(out,0);
    }

    Controller.Decision suggest(byte[] rgb) {
        var state=pace.brain.state;
        int before=state.steps;
        previousTurn=state.integralYaw;
        previousPitch=state.integralPitch;
        previousDelay=state.delay;
        var original=pace.predict(rgb);
        sparse=false;
        if(original==null || state.steps==before)return original;
        previous=tick;
        tick=(int)((pace.last-pace.edge+STEP/2)/STEP+1);
        int width=Math.min(8,tick),history=pace.history;
        density=Integer.bitCount(history)/(float)width;
        int age=lastJump==0?32:tick-lastJump;
        eligible=tick>=9 && age>=12;
        if(width<3||Integer.bitCount(history)*8>=7*width)return original;
        sparse=true;
        System.arraycopy(state.x,0,x,0,CourseBrain.N);
        for(int i=0;i<4;i++)x[68+i]=(float)clip(pace.brain.out[i]*(i==3?.25:1),2);
        for(int i=0;i<8;i++)x[72+i]=(history>>>i)&1;
        x[80]=Math.min(age,12)/12f;
        x[81]=eligible?1:0;
        x[82]=Math.min(tick,12)/12f;
        x[83]=density;
        x[84]=Math.min(tick-previous,4)/4f;
        x[85]=(float)clip(previousTurn/35,2);
        x[86]=age<=12?1:0;
        x[87]=age<=12?age*(12-age)/36f:0;
        if(net==null)return original;
        net.forward(x,h1,h2,out);
        return new Controller.Decision(true,false,out[1]<-.45f,out[1]>.45f,eligible&&out[2]>0,
            true,false,original.pitchDelta(),(float)clip(6*out[0],6));
    }

    // Update the hidden motor history with the correction actually requested,
    // even when an external supervisor supplied the training action.
    void remember(Controller.Decision d) {
        if(d==null||d==RELEASE)return;
        var state=pace.brain.state;
        if(eligible&&d.jump())lastJump=tick;
        state.lastYaw=d.yawDelta();
        state.lastPitch=d.pitchDelta();
        state.integralYaw=previousTurn+state.lastYaw;
        state.integralPitch=previousPitch+state.lastPitch;
        state.side=d.right()?1:d.left()?-1:0;
        state.delay=d.jump()?0:Math.min(32,previousDelay+1);
    }
    Controller.Decision predict(byte[] rgb) {
        var action=suggest(rgb);
        remember(action);
        return action;
    }
}
