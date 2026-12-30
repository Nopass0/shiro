package dev.shiro.motion;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.util.Arrays;

/**
 * Bounded two-axis camera calibration. All input comes from the current
 * frozen RGB model, two short summaries of prior observations and the gap.
 * No key transitions, sign changes or larger absolute angles are possible.
 */
final class Drift {
    private static final int WIDTH = 16, CURRENT = 36, LAST = 52, EMA = 68;
    private static final int INPUT = 91, HIDDEN = 40, OUTPUT = 4;
    private final float[] mean, scale, a, b, c, d;
    private final float[] history = new float[INPUT], x = new float[INPUT];
    private final float[] h = new float[HIDDEN], p = new float[OUTPUT];
    private int gap, recent, span;

    static Drift load() {
        try (var stream = Drift.class.getResourceAsStream("/shiro/drift.bin")) {
            if (stream==null) throw new IllegalStateException("Drift weights missing");
            return new Drift(new DataInputStream(new BufferedInputStream(stream)));
        } catch (IOException error) {
            throw new IllegalStateException("Invalid Drift weights", error);
        }
    }

    Drift(DataInputStream stream) throws IOException {
        if (stream.readInt()!=0x53484431) throw new IOException("Drift version");
        mean = read(stream,INPUT);
        scale = read(stream,INPUT);
        for (float s:scale) if (s<=0 || s>10.01f) throw new IOException("scale");
        a = read(stream,HIDDEN*INPUT);
        b = read(stream,HIDDEN);
        c = read(stream,OUTPUT*HIDDEN);
        d = read(stream,OUTPUT);
        if (stream.read()!=-1) throw new IOException("trailing data");
    }

    private static float[] read(DataInputStream stream, int size) throws IOException {
        float[] out = new float[size];
        for (int i=0; i<size; i++) {
            float v=stream.readFloat();
            if (!Float.isFinite(v) || Math.abs(v)>256) throw new IOException("weight");
            out[i]=v;
        }
        return out;
    }

    void repeat() {
        if (gap<1 || gap>=4) throw new IllegalStateException("unexpected duplicate");
        gap++;
        record(0);
    }

    private void record(int observed) {
        recent=((recent<<1)|observed)&255;
        span=Math.min(8,span+1);
    }

    private void forward() {
        for (int i=0; i<INPUT; i++)
            x[i]=Math.max(-6f,Math.min(6f,(history[i]-mean[i])*scale[i]));
        int k=0;
        for (int i=0; i<HIDDEN; i++) {
            float sum=b[i];
            for(float v:x) sum+=v*a[k++];
            h[i]=(float)Math.tanh(sum);
        }
        k=0;
        for (int i=0; i<OUTPUT; i++) {
            float sum=d[i];
            for(float v:h) sum+=v*c[k++];
            p[i]=1f/(1f+(float)Math.exp(-sum));
        }
    }

    static float limit(float initial,float gain) {
        float high=Math.abs(initial);
        float low=high>=.75f ? Math.min(high,.751f) : 0f;
        return Math.copySign(Math.min(high,low+gain*(high-low)),initial);
    }

    Controller.Decision fresh(Controller model, Controller.Decision proposal) {
        if (gap!=0) {
            for (int i=0; i<WIDTH; i++) {
                float old=history[CURRENT+i];
                history[LAST+i]=old;
                history[EMA+i]=.3f*old+.7f*history[EMA+i];
            }
        }
        var logits=model.scores();
        var plan=model.forecast();
        var picture=model.features();
        System.arraycopy(logits,0,history,0,7);
        System.arraycopy(logits,24,history,7,15);
        System.arraycopy(plan,0,history,22,7);
        history[29]=proposal.forward()?1:0;
        history[30]=proposal.back()?1:0;
        history[31]=proposal.left()?1:0;
        history[32]=proposal.right()?1:0;
        history[33]=proposal.jump()?1:0;
        history[34]=proposal.sprint()?1:0;
        history[35]=proposal.sneak()?1:0;
        history[CURRENT]=proposal.pitchDelta();
        history[CURRENT+1]=proposal.yawDelta();
        for (int i=0; i<2; i++) {
            float angle=history[CURRENT+i];
            history[CURRENT+2+i]=Math.abs(angle);
            history[CURRENT+4+i]=Math.abs(angle)>=.75f ? Math.signum(angle) : 0;
            history[84+i]=Math.signum(angle)*history[LAST+i];
            history[86+i]=Math.signum(angle)*history[EMA+i];
            history[88+i]=Math.abs(angle-history[LAST+i]);
        }
        System.arraycopy(plan,9,history,CURRENT+6,2);
        System.arraycopy(picture,240,history,CURRENT+8,4);
        for (int i=0; i<4; i++) history[CURRENT+12+i]=Math.abs(history[CURRENT+6+i]);
        record(1);
        int elapsed=gap;
        history[90]=elapsed;
        gap=1;
        if (elapsed==0) return proposal; // first observation after arming is always neutral

        forward();
        boolean quiet=Math.abs(proposal.yawDelta())<.75f;
        for (int i=29; i<36; i++) quiet &= history[i]==0;
        // A sparse trial cannot compensate for a suppressed action on a
        // duplicate. Require stronger evidence before muting its pitch.
        float cut=((float)Integer.bitCount(recent)/span)*(quiet?.25f:.5f);
        float pitch=proposal.pitchDelta();
        boolean mute=Math.abs(pitch)>=.75f && p[2]<cut*p[3];
        return new Controller.Decision(proposal.forward(),proposal.back(),proposal.left(),
            proposal.right(),proposal.jump(),proposal.sprint(),proposal.sneak(),
            mute ? 0f : limit(pitch,p[0]),limit(proposal.yawDelta(),p[1]));
    }

    void clear() {
        gap=recent=span=0;
        Arrays.fill(history,0);
        Arrays.fill(x,0);
        Arrays.fill(h,0);
        Arrays.fill(p,0);
    }

    boolean cleared() {
        if (gap!=0 || recent!=0 || span!=0) return false;
        for (var row:new float[][]{history,x,h,p}) for(float v:row) if(v!=0) return false;
        return true;
    }
}
