package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;

/**
 * Replay-only visual history, no world, pose label or access to the cooldown.
 * Only restore a request the frozen Timing proposed while pressing forward.
 */
final class Takeoff {
    private static final int N = 25, H = 32, K = 3, LAST = 8;
    private static final int[] INDEX = {0,4,5,22,26,31,32,33,34,35,39,40,42,129,130};
    private static final int[] POOL = {1,4,6,7,6};
    private final float[] mean, scale, a, b, out, bias;
    private final float threshold;
    private final float[] x = new float[N], tmp = new float[N];
    private final float[] history = new float[LAST*POOL.length];
    private final int[] when = new int[LAST];
    private int tick, seen;

    static Takeoff load() {
        try (var in=Takeoff.class.getResourceAsStream("/shiro/takeoff.bin")) {
            if (in==null) throw new IOException("Missing Takeoff weights");
            return new Takeoff(new DataInputStream(new BufferedInputStream(in)));
        } catch(IOException error) {
            throw new IllegalStateException("Invalid Takeoff weights",error);
        }
    }

    private static void read(DataInputStream in,float[] dest,int slot) throws IOException {
        int size=dest.length/K;
        for(int i=slot*size; i<(slot+1)*size; ++i) {
            float v=in.readFloat();
            if (!Float.isFinite(v)||Math.abs(v)>256) throw new IOException("weight");
            dest[i]=v;
        }
    }

    Takeoff(DataInputStream in) throws IOException {
        if(in.readInt()!=0x53485431) throw new IOException("header");
        threshold=in.readFloat();
        if(!(threshold>0&&threshold<1)) throw new IOException("cutoff");
        mean=new float[N*K]; scale=new float[N*K];
        a=new float[H*N*K]; b=new float[H*K]; out=new float[H*K]; bias=new float[K];
        for(int i=0;i<K;i++) {
            read(in,mean,i); read(in,scale,i);
            read(in,a,i); read(in,b,i); read(in,out,i); read(in,bias,i);
        }
        for(float s:scale) if(!(s>0&&s<=10.01f)) throw new IOException("scale");
        if(in.read()!=-1) throw new IOException("trailing");
    }

    void advance() { tick++; }

    void observe(float[] pulse,Controller.Decision d) {
        Arrays.fill(x,0);
        for(int i=0;i<INDEX.length;i++) x[i]=pulse[INDEX[i]];
        x[5]=Math.abs(x[5]); x[12]=Math.abs(x[12]);
        x[15]=d.pitchDelta(); x[16]=Math.abs(d.yawDelta());
        // x[17] is the time since this observation, zero on an accepted frame.
        float total=0;
        for(int i=1;i<=seen;i++){
            int k=(tickIndex()-i)&(LAST-1);
            float age=tick-when[k];
            float weight=(float)Math.exp(-age/5f);
            total+=weight;
            for(int j=0;j<POOL.length;j++) x[18+j]+=weight*history[k*POOL.length+j];
        }
        for(int j=0;j<POOL.length;j++) {
            x[18+j]/=Math.max(1f,total);
            float v=x[POOL[j]];
            history[tickIndex()*POOL.length+j]=j==4?Math.abs(v):v;
        }
        when[tickIndex()]=tick;
        sequence++;
        seen=Math.min(LAST,seen+1);
    }

    private int sequence;
    private int tickIndex(){return sequence&(LAST-1);}

    private float predict(int k) {
        for(int j=0;j<N;j++) {
            int i=k*N+j;
            tmp[j]=Math.max(-5f,Math.min(5f,(x[j]-mean[i])*scale[i]));
        }
        float sum=bias[k];
        for(int i=k*H;i<(k+1)*H;i++) {
            float h=b[i];
            for(int j=0;j<N;j++) h+=tmp[j]*a[i*N+j];
            sum+=(float)Math.tanh(h)*out[i];
        }
        // Residual proposal is always zero in the restoration branch.
        return 1f/(1f+(float)Math.exp(1f-sum));
    }

    boolean restore(boolean pulseJump) {
        if(tick<9||x[14]>=.875f||x[9]==0||x[10]==0) return false;
        x[23]=pulseJump?1:0;
        float sum=0;
        for(int i=0;i<K;i++) sum+=predict(i);
        return sum/K>=threshold;
    }

    void clear() {
        tick=seen=sequence=0;
        Arrays.fill(x,0); Arrays.fill(tmp,0); Arrays.fill(history,0); Arrays.fill(when,0);
    }

    boolean cleared() {
        if(tick!=0||seen!=0||sequence!=0) return false;
        for(int v:when) if(v!=0) return false;
        for(float[] row:new float[][]{x,tmp,history})
            for(float v:row) if(v!=0) return false;
        return true;
    }
}
