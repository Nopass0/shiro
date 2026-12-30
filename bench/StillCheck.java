package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;

/** Read development descriptors and verify the same binary as the RGB replay. */
public final class StillCheck {
    static void selftest(Still detector) {
        byte[] a=new byte[Delta.BYTES],b=new byte[Delta.BYTES];
        if(detector.observed(a,b))throw new AssertionError("duplicate");
        for(int j=0;j<a.length;j++){
            a[j]=(byte)(j*73+4);
            b[j]=(byte)(j*21+35);
        }
        byte[] copy=a.clone();
        boolean real=detector.observed(a,b);
        if(!real || !Arrays.equals(a,copy))throw new AssertionError("live or mutation");
        detector.clear();
        if(!detector.observed(a,b)||detector.observed(copy,a))
            throw new AssertionError("residual state");
        try {
            detector.observed(a,new byte[23]);
            throw new AssertionError("length");
        } catch (IllegalArgumentException expected) {}
        detector.clear();
    }

    public static void main(String[] args)throws Exception {
        Still model=Still.load();
        selftest(model);
        int n=Integer.parseInt(args[0]);
        if(n<1||n>1_000_000)throw new IllegalArgumentException("count");
        try(var in=new DataInputStream(new BufferedInputStream(System.in));
            var out=new DataOutputStream(new BufferedOutputStream(System.out))) {
            float[] x=new float[Delta.SIZE];
            for(int i=0;i<n;i++){
                for(int j=0;j<x.length;j++)x[j]=in.readFloat();
                float p=model.score(x);
                if(!Float.isFinite(p)||p<0||p>1)throw new AssertionError("score");
                out.writeFloat(p);
            }
            if(in.read()!=-1)throw new IOException("trailing data");
            Arrays.fill(x,0);
            model.clear();
        }
    }
}
