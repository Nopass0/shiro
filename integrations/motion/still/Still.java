package dev.shiro.motion;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.util.Arrays;

/** Pair classifier. It can veto a change, but cannot re-enable an exact duplicate. */
final class Still {
    private final Delta delta = new Delta();
    private final float[] m, s, a, b, c;
    private final float bias, threshold;

    static Still load() {
        try (var stream = Still.class.getResourceAsStream("/shiro/still.bin")) {
            if(stream==null) throw new IllegalStateException("Missing refresh classifier");
            return new Still(new DataInputStream(new BufferedInputStream(stream)));
        } catch(IOException problem) {
            throw new IllegalStateException("Invalid refresh weights",problem);
        }
    }

    Still(DataInputStream source) throws IOException {
        if (source.readInt()!=0x53544431)throw new IOException("version");
        int h=source.readInt();
        if (h<1||h>64)throw new IOException("hidden width");
        m=read(source,Delta.SIZE);
        s=read(source,Delta.SIZE);
        a=read(source,h*Delta.SIZE);
        b=read(source,h);
        c=read(source,h);
        bias=read(source,1)[0];
        threshold=read(source,1)[0];
        if(threshold<0||threshold>1||source.read()!=-1)throw new IOException("threshold or length");
    }

    private static float[] read(DataInputStream in,int n)throws IOException {
        float[] arr=new float[n];
        for(int i=0;i<n;i++){
            arr[i]=in.readFloat();
            if(!Float.isFinite(arr[i])||Math.abs(arr[i])>256)throw new IOException("parameter");
        }
        return arr;
    }

    float probability(byte[] rgb,byte[] anchor) {
        if(!delta.compare(rgb,anchor))return 0;
        return score(delta.x);
    }

    // Consumes scratch space. Also used to check every development pair
    // against the training implementation before independent replay.
    float score(float[] x) {
        if(x.length != Delta.SIZE)throw new IllegalArgumentException("feature width");
        for(int j=0;j<x.length;j++)x[j]=Math.max(-6f,Math.min(6f,(x[j]-m[j])*s[j]));
        float logit=bias;
        for(int k=0;k<c.length;k++){
            float v=b[k];
            for(int j=0;j<x.length;j++)v+=x[j]*a[k*x.length+j];
            logit+=c[k]*(float)Math.tanh(v);
        }
        return 1f/(1f+(float)Math.exp(-logit));
    }

    boolean observed(byte[] rgb,byte[] anchor){
        if (Arrays.equals(rgb,anchor))return false;
        return probability(rgb,anchor)>=threshold;
    }

    void clear() { delta.clear(); }
}
