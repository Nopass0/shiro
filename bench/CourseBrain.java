package dev.shiro.motion;

import java.io.*;
import java.nio.file.*;
import java.util.Arrays;
import java.util.function.LongSupplier;
import net.minecraft.class_310;
import static dev.shiro.motion.MotionCourse.*;

/**
 * RGB-only gate specialist. This file is not in the mod. It cannot see the
 * layout, pose, simulator, true motion, ground state or teacher annotations.
 * The prior is a short history of its own proposed commands.
 */
final class CourseBrain implements ShiroMotion.Source {
    static final int N=68,H1=48,H2=24,Y=4, HEADER=0x43475231;
    static final int COUNT=(N+1)*H1+(H1+1)*H2+(H2+1)*Y;
    static final class Net {
        final float[] w;
        Net(Path path) throws IOException {
            check(Files.size(path)==4L+COUNT*4,"network size");
            w=new float[COUNT];
            try(DataInputStream in=new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
                check(in.readInt()==HEADER,"network header");
                for(int j=0;j<COUNT;j++){
                    w[j]=in.readFloat();
                    check(Float.isFinite(w[j])&&Math.abs(w[j])<=100,"invalid parameter");
                }
            }
        }
        int layer(float[] x,float[] y,int n,boolean finalLayer) {
            int bias=n+x.length*y.length;
            for(int i=0;i<y.length;i++) {
                float value=w[bias+i];
                for(float v:x)value+=v*w[n++];
                y[i]=finalLayer?value:Math.max(0,value);
            }
            return bias+y.length;
        }
        void forward(float[] in,float[] h1,float[] h2,float[] out) {
            int k=layer(in,h1,0,false);
            k=layer(h1,h2,k,false);
            check(layer(h2,out,k,true)==COUNT,"model offsets");
        }
    }

    /** Two marker colors characterize the procedurally generated task. */
    static final class Features {
        final float[] x=new float[N];
        final int[] bars=new int[W],top=new int[W],bottom=new int[W];
        int delay=32, steps;
        float lastYaw,lastPitch,integralYaw,integralPitch,side,forward;
        float prevLeft,prevRight,prevHeight;
        void clear(){
            Arrays.fill(x,0);
            Arrays.fill(bars,0);
            Arrays.fill(top,0);
            Arrays.fill(bottom,0);
            delay=32;
            steps=0;
            lastYaw=lastPitch=integralYaw=integralPitch=side=forward=0;
            prevLeft=prevRight=prevHeight=0;
        }
        void remember(Controller.Decision d){
            steps++;
            delay=d.jump()?0:Math.min(32,delay+1);
            lastYaw=d.yawDelta();
            lastPitch=d.pitchDelta();
            integralYaw+=lastYaw;
            integralPitch+=lastPitch;
            forward=d.forward()?1:0;
            side=(d.right()?1:0)-(d.left()?1:0);
        }

        float[] see(byte[] picture) {
            Arrays.fill(x,0);
            Arrays.fill(bars,0);
            Arrays.fill(top,H);
            Arrays.fill(bottom,0);
            int count=0,low=0,hi=0;
            int min=W,max=0,y0=H,y1=0,red0=W,red1=0;
            double mean=0,red=0;
            for(int i=0;i<H;i++)for(int j=0;j<W;j++) {
                int k=(i*W+j)*3,r=picture[k]&255,g=picture[k+1]&255,b=picture[k+2]&255;
                if(g>145&&b>138&&r<55&&Math.abs(g-b)<24) {
                    bars[j]++;
                    top[j]=Math.min(top[j],i);
                    bottom[j]=i;
                    x[16+(i>>4)]+=1;
                    mean+=j;
                    count++;
                    min=Math.min(min,j);
                    max=Math.max(max,j);
                }
                if((r>165&&g<117&&b<103&&r>2*g) || (r>231&&g>194&&b>96&&b<147)) {
                    x[21+(i>>3)]+=1;x[30+(j>>4)]+=1;
                    red0=Math.min(red0,j);red1=Math.max(red1,j);
                    y0=Math.min(y0,i);y1=Math.max(y1,i);
                    red+=j;
                    hi++;
                }
            }
            int left=0,right=0,peak=0;
            for(int i=0;i<W;i++) {
                peak=Math.max(peak,bars[i]);
                x[i>>3]=Math.max(x[i>>3],bars[i]/72f);
            }
            if(count>0) {
                left=W;right=0;
                for(int i=0;i<W;i++)if(2*bars[i]>=peak) {
                    left=Math.min(left,i);right=i;low++;
                }
            }
            for(int i=16;i<38;i++)x[i]=Math.min(1.7f,x[i]/(i<21?125f:180f));
            x[38]=peak/72f;
            x[39]=count==0?0:(float)(mean/count/64-1);
            x[40]=count==0?0:min/64f-1;
            x[41]=count==0?0:max/64f-1;
            x[42]=count==0?0:left/64f-1;
            x[43]=count==0?0:right/64f-1;
            x[44]=count==0?0:top[left]/72f;
            x[45]=count==0?0:bottom[left]/72f;
            x[46]=count==0?0:top[right]/72f;
            x[47]=count==0?0:bottom[right]/72f;
            x[48]=Math.min(2f,low/18f);
            x[49]=Math.min(2f,hi/512f);
            x[50]=hi==0?0:y0/72f;
            x[51]=hi==0?0:y1/72f;
            x[52]=hi==0?0:red0/64f-1;
            x[53]=hi==0?0:red1/64f-1;
            x[54]=hi==0?0:(float)(red/hi/64-1);
            x[55]=x[42]-prevLeft;
            x[56]=x[43]-prevRight;
            x[57]=x[38]-prevHeight;
            prevLeft=x[42];prevRight=x[43];prevHeight=x[38];
            x[58]=lastYaw/5;
            x[59]=lastPitch/3;
            x[60]=(float)clip(integralYaw/30,2);
            x[61]=(float)clip(integralPitch/10,2);
            x[62]=side;
            x[63]=forward;
            x[64]=Math.min(delay,12)/12f;
            x[65]=steps==0?1:0;
            x[66]=count==0?0:1;
            x[67]=hi==0?0:1;
            return x;
        }
    }

    final Features state=new Features();
    final byte[] last=new byte[W*H*3];
    final float[] h1=new float[H1],h2=new float[H2],out=new float[Y];
    final Net policy;
    final LongSupplier clock;
    long lastSeen;
    GamePixels pixels;
    int repeats;
    CourseBrain(Net policy,LongSupplier clock){this.policy=policy;this.clock=clock;}
    @Override public void initialize() {}
    @Override public void clear() {
        state.clear();
        lastSeen=0;
        repeats=0;
        Arrays.fill(last,(byte)0);
        Arrays.fill(h1,0);
        Arrays.fill(h2,0);
        Arrays.fill(out,0);
        if(pixels!=null){pixels.dispose();pixels=null;}
    }
    @Override public void observe(Controller.Lesson lesson,int mask) {throw new AssertionError();}
    @Override public void useLesson(Controller.Lesson lesson) {throw new AssertionError();}
    Controller.Decision decide(float[] x) {
        policy.forward(x,h1,h2,out);
        float turn=(float)clip(out[0]*5,5);
        float pitch=(float)clip(out[1]*3,3);
        return new Controller.Decision(true,false,out[2]<-.45f,out[2]>.45f,out[3]>-.55f,
                                       true,false,pitch,turn);
    }
    Controller.Decision predict(byte[] rgb) {
        boolean detail=false;
        for(int i=3;i<rgb.length;i+=3)if(rgb[i]!=rgb[0]||rgb[i+1]!=rgb[1]||rgb[i+2]!=rgb[2]){
            detail=true;
            break;
        }
        if(!detail)return null;
        long now=clock.getAsLong();
        if(state.steps!=0) {
            long age=now-lastSeen;
            if(age<0 || age>FreshMotion.Capture.TIMEOUT)return null;
            if(Arrays.equals(last,rgb))return ++repeats>=4 || age>=FreshMotion.Capture.TIMEOUT?null:RELEASE;
        }
        lastSeen=now;
        repeats=0;
        System.arraycopy(rgb,0,last,0,rgb.length);
        float[] x=state.see(rgb);
        // This policy is only for our exercise. Missing landmarks at the start
        // must never be taken as an instruction to walk into an unrelated scene.
        if(state.steps==0 && (x[66]==0 || x[67]==0))return null;
        Controller.Decision d=decide(x);
        state.remember(d);
        return d;
    }
    @Override public Controller.Decision next(class_310 client) {
        var game=client.method_1522();
        if(game.field_1480!=W||game.field_1477!=H)return null;
        if(pixels==null)pixels=new GamePixels();
        try {
            return predict(pixels.read(game.field_1476,game.method_30277(),W,H));
        } finally {pixels.erase();}
    }
}
