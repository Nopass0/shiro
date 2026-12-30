package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;

/**
 * Offline candidate. Suppression only, after Drift. Never replay the withheld
 * movement on later frames. All state below belongs to a single short trial.
 */
final class Brush {
    static final double STEP=.0125, NET=.035, TOTAL=.125;
    private static final int INPUT=141, HIDDEN=20, OUTPUT=10;
    private static final Controller.Decision STILL=new Controller.Decision(
        false,false,false,false,false,false,false,0f,0f);
    private final float[] mean, scale, a, b, w, bias;
    private final float[] x=new float[INPUT], h=new float[HIDDEN];
    private double pitch, yaw, used;

    static Brush load() {
        try (var stream=Brush.class.getResourceAsStream("/shiro/brush.bin")) {
            if(stream==null) throw new IOException("Missing Brush weights");
            return new Brush(new DataInputStream(new BufferedInputStream(stream)));
        } catch(IOException error) {
            throw new IllegalStateException("Invalid Brush",error);
        }
    }

    Brush(DataInputStream in) throws IOException {
        if(in.readInt()!=0x53484231) throw new IOException("Brush version");
        mean=read(in,INPUT);
        scale=read(in,INPUT);
        for(float v:scale) if(v<=0 || v>10.001f) throw new IOException("Brush scale");
        a=read(in,INPUT*HIDDEN);
        b=read(in,HIDDEN);
        w=read(in,HIDDEN*OUTPUT);
        bias=read(in,OUTPUT);
        if(in.read()!=-1) throw new IOException("Trailing data");
    }

    private static float[] read(DataInputStream in,int n) throws IOException {
        float[] result=new float[n];
        for(int i=0;i<n;i++) {
            float v=in.readFloat();
            if(!Float.isFinite(v)||Math.abs(v)>256) throw new IOException("Brush weights");
            result[i]=v;
        }
        return result;
    }

    void clear() {
        pitch=yaw=used=0;
        Arrays.fill(x,0f);
        Arrays.fill(h,0f);
    }

    boolean cleared() {
        if(pitch!=0 || yaw!=0 || used!=0) return false;
        for(float v:x) if(v!=0) return false;
        for(float v:h) if(v!=0) return false;
        return true;
    }

    private static float log(float angle,float gain) {
        return (float)Math.log1p(Math.abs(angle)*gain);
    }

    private float estimate(int i) {
        float v=bias[i];
        int j=HIDDEN*i;
        for(float u:h) v+=w[j++]*u;
        return 1f/(1f+(float)Math.exp(-v));
    }

    private float risk(float[] history, float fraction, float dp, float dy) {
        x[0]=log(dp,512);
        x[1]=log(dy,512);
        x[2]=log(history[36],512);
        x[3]=log(history[37],512);
        x[4]=fraction;
        int k=5;
        for(int i=42;i<90;i+=16) {
            for(int j=0;j<6;j++) x[k++]=log(history[i+j],128);
        }
        System.arraycopy(history,0,x,23,7);
        System.arraycopy(history,22,x,30,7);
        System.arraycopy(history,36,x,37,4);
        System.arraycopy(history,52,x,41,4);
        System.arraycopy(history,68,x,45,4);
        x[49]=history[90];
        System.arraycopy(history,0,x,50,91);
        for(int i=0;i<INPUT;i++)
            x[i]=Math.min(6,Math.max(-6,(x[i]-mean[i])*scale[i]));
        k=0;
        for(int i=0;i<HIDDEN;i++) {
            float v=b[i];
            for(float u:x) v+=a[k++]*u;
            h[i]=(float)Math.tanh(v);
        }
        return estimate(4)-.1f*estimate(2);
    }

    Controller.Decision apply(float[] history,float fraction,Controller.Decision d) {
        if (d.forward()||d.back()||d.left()||d.right()||d.jump()||d.sprint()||d.sneak())
            return d;
        float dp=d.pitchDelta(),dy=d.yawDelta();
        if (!Float.isFinite(dp) || !Float.isFinite(dy))
            throw new IllegalArgumentException("Non-finite displacement");
        double amount=Math.abs((double)dp)+Math.abs((double)dy);
        if (amount==0 || amount>STEP || used+amount>TOTAL) return d;
        if (Math.abs(pitch+dp)+Math.abs(yaw+dy)>NET) return d;
        if (!(risk(history,fraction,dp,dy)<.045f)) return d;
        used+=amount;
        pitch+=dp;
        yaw+=dy;
        return STILL;
    }
}
