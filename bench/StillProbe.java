package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;

/** Offline-only replay. The guard can silence existing proposals. Never invent one. */
public final class StillProbe {
    static final int N=160;
    static final int[] MIXED={1,2,1,4,1,3,1,1,2,2,3,1,2,1,4};
    static final int[][] RATE={{1},{2},{4},MIXED};
    static final int START=87,END=101;
    static final int GRID=4;
    static final int FULL=0,STOP=1;
    private static final Controller.Decision OFF=PulseReplay.OFF;

    static final class Gate {
        private final Still detector=Still.load();
        private final boolean neural;
        private final Controller network=Controller.load();
        private final byte[] anchor=new byte[Delta.BYTES];
        private boolean live;
        private int age;

        Gate(boolean neural) {this.neural=neural;}

        void reset(){
            age=-1;
            live=true;
            network.reset();
            detector.clear();
            Arrays.fill(anchor,(byte)0);
        }

        void evaluate(byte[] rgb,DataOutputStream out) throws IOException{
            long tic=System.nanoTime(),feature=0;
            Controller.Decision d=OFF;
            if(live) {
                boolean fresh=age<0 || (neural?detector.observed(rgb,anchor):!Arrays.equals(rgb,anchor));
                feature=System.nanoTime()-tic;
                if(fresh){
                    age=0;
                    System.arraycopy(rgb,0,anchor,0,anchor.length);
                    d=network.tick(rgb);
                } else if(++age>=4) {
                    live=false;
                    age=-1;
                    network.reset();
                    detector.clear();
                    Arrays.fill(anchor,(byte)0);
                }
            }
            long ns=System.nanoTime()-tic;
            out.writeByte(age);
            PulseReplay.write(out,d);
            out.writeInt(Math.toIntExact(feature));
            out.writeInt(Math.toIntExact(ns));
        }
    }

    static void run(Gate a,Gate b,byte[][] source,byte[] display,int segment,int kind,
                    int mode,boolean freeze,long seed,DataOutputStream out)throws IOException{
        int cursor=segment*7,next=0,last=-1,same=0;
        int[] steps=RATE[kind];
        a.reset();b.reset();
        for(int t=0;t<N;t++) {
            if(next==t){
                int chosen=freeze&&t>=START&&t<END?START-1:t;
                same=last>=0&&Arrays.equals(source[last],source[chosen])?same+1:0;
                last=chosen;
                next+=steps[cursor++%steps.length];
            }else same++;
            StillPairs.paint(display,source[last],mode,seed,t);
            boolean reverse=(segment+mode+kind+t)%2==1;
            out.writeByte(same);
            out.writeBoolean(reverse);
            (reverse?b:a).evaluate(display,out);
            (reverse?a:b).evaluate(display,out);
        }
    }

    public static void main(String[] args)throws Exception{
        int n=Integer.parseInt(args[0]), maximum=Integer.parseInt(args[1]);
        long seed=Long.parseLong(args[2]);
        String plan=args[3]; // provided to the replay, never to the classifier
        if(n<N||n>20000||maximum<1||maximum>n/N)throw new IllegalArgumentException("frames");
        Gate a=new Gate(false),b=new Gate(true);
        byte[][] source=new byte[N][Delta.BYTES];
        byte[] output=new byte[Delta.BYTES];
        try(var in=new DataInputStream(new BufferedInputStream(System.in));
            var out=new DataOutputStream(new BufferedOutputStream(System.out))) {
            int selected=0;
            for(int j=0;j<n/N;j++){
                for(byte[] f:source)in.readFully(f);
                if(j!=selected*(n/N)/maximum)continue;
                long overlay=seed+j*773L;
                for(String trial:plan.split(",")){
                    String[] terms=trial.split("-");
                    int kind=Integer.parseInt(terms[0]);
                    int mode=Integer.parseInt(terms[1]);
                    boolean freeze=Integer.parseInt(terms[2])==STOP;
                    run(a,b,source,output,j,kind,mode,freeze,overlay,out);
                }
                selected++;
            }
            if(selected!=maximum)throw new IOException("skipped window");
            for(int i=0;i<n%N;i++)in.readFully(source[i]);
            if(in.read()!=-1)throw new IOException("trailing frames");
        }finally{
            a.reset();b.reset();
            Arrays.fill(output,(byte)0);
            for(byte[] f:source)Arrays.fill(f,(byte)0);
        }
    }
}
