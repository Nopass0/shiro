package dev.shiro.motion;

import java.io.*;
import java.nio.file.*;
import java.util.Arrays;
import java.util.function.LongSupplier;
import net.minecraft.class_310;
import static dev.shiro.motion.MotionCourse.*;

/**
 * Small 5-Hz motor adapter. Its input is the current RGB policy's activation
 * and a ring of older observations + the adapter's own requested actions.
 * No player position, future frame scheduling, map ID or ground contact.
 */
class PrismMotor implements ShiroMotion.Source {
    static final int LAG=4, EACH=24, N=72+LAG*EACH, A=48, B=24, Y=2;
    static final int COUNT=(N+1)*A+(A+1)*B+(B+1)*Y;
    static final class Correction {
        final float[] w=new float[COUNT];
        Correction(Path file)throws IOException {
            try(var in=new DataInputStream(new BufferedInputStream(Files.newInputStream(file)))){
                check(in.readInt()==0x53504d31,"adapter format");
                for(int i=0;i<w.length;i++) {
                    w[i]=in.readFloat();
                    check(Float.isFinite(w[i]) && Math.abs(w[i])<128,"adapter weights");
                }
                check(in.read()==-1,"adapter length");
            }
        }
        int linear(float[] x,float[] y,int offset,boolean last) {
            int bias=offset+x.length*y.length;
            for(int j=0;j<y.length;j++){
                float value=w[bias+j];
                for(float v:x)value+=v*w[offset++];
                y[j]=last?value:Math.max(0,value);
            }
            return bias+y.length;
        }
        void predict(float[] x,float[] a,float[] b,float[] y) {
            int offset=linear(x,a,0,false);
            offset=linear(a,b,offset,false);
            check(linear(b,y,offset,true)==COUNT,"layer sizes");
        }
    }
    final CoursePace base;
    final Correction model;
    final float[] input=new float[N], a=new float[A], b=new float[B], pred=new float[Y];
    final float gain;
    int tick;
    PrismMotor(CourseBrain.Net net,LongSupplier clock,Correction model,float gain){
        this.base=new CoursePace(net,clock,0); this.model=model;this.gain=gain;
    }
    public void initialize(){base.initialize();}
    public void clear(){
        base.clear();tick=0;
        for(float[] v:new float[][]{input,a,b,pred})Arrays.fill(v,0);
    }
    public void observe(Controller.Lesson lesson,int mask){throw new AssertionError();}
    public void useLesson(Controller.Lesson lesson){throw new AssertionError();}
    Controller.Decision steer(Controller.Decision action, float yaw,float side){
        // Reduce high-frequency steering when the camera catches up. Never
        // move on an empty frame, or touch camera pitch or forward speed.
        return new Controller.Decision(action.forward(),action.back(),side<-.48f,side>.48f,
            action.jump() || tick>=9,action.sprint(),action.sneak(),
            action.pitchDelta(),(float)clip(yaw,11));
    }
    Controller.Decision apply(Controller.Decision d, int gap) {
        if(gap<4 || Integer.bitCount(base.history)>2)return d;
        if(gain==0)return steer(d,d.yawDelta(),d.left()?-1:d.right()?1:0);
        if(model==null)return d;
        model.predict(input,a,b,pred);
        float blend=(1-gain)*d.yawDelta()+gain*pred[0]*10;
        return steer(d,blend,pred[1]);
    }
    public Controller.Decision next(class_310 client) {
        var policy=base.brain;
        int old=policy.state.steps,previous=tick;
        int priorDelay=policy.state.delay;
        Controller.Decision d=base.next(client);
        if(d==null || old==policy.state.steps)return d;
        tick=(int)((base.last-base.edge+STEP/2)/STEP+1);
        int gap=tick-previous;
        var state=policy.state;
        System.arraycopy(state.x,0,input,0,68);
        System.arraycopy(policy.out,0,input,68,4);
        Controller.Decision choice=apply(d,gap);
        System.arraycopy(input,72,input,72+EACH,(LAG-1)*EACH);
        System.arraycopy(input,38,input,72,17);
        int p=72+17;
        input[p++]=policy.out[0];
        input[p++]=policy.out[2];
        input[p++]=policy.out[3];
        input[p++]=choice.left()?-1:choice.right()?1:0;
        input[p++]=choice.yawDelta()/10f;
        input[p++]=choice.jump()?1:0;
        input[p++]=gap/4f;
        check(p==72+EACH,"history layout");
        state.side=choice.left()?-1:choice.right()?1:0;
        state.integralYaw+=choice.yawDelta()-d.yawDelta();
        state.lastYaw=choice.yawDelta();
        state.delay=choice.jump()?0:Math.min(32,priorDelay+1);
        return choice;
    }
}
