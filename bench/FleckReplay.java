package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;
import static dev.shiro.motion.StillProbe.*;

/** Three interleaved replays of a video under identical display faults. */
public final class FleckReplay {
    static final class Observer {
        private final Still gate;
        private final Controller motor=Controller.load();
        private final byte[] accepted=new byte[Delta.BYTES];
        private int age;
        private boolean running;

        Observer(String file)throws IOException {
            if(file==null)gate=null;
            else try(var stream=FleckReplay.class.getResourceAsStream("/shiro/"+file+".bin")){
                if(stream==null)throw new IOException("missing model");
                gate=new Still(new DataInputStream(new BufferedInputStream(stream)));
            }
        }
        void reset() {
            motor.reset();
            if(gate!=null)gate.clear();
            Arrays.fill(accepted,(byte)0);
            running=true;
            age=-1;
        }
        void tick(byte[] rgb,DataOutputStream writer)throws IOException {
            long start=System.nanoTime(),cost=0;
            var action=PulseReplay.OFF;
            if(running) {
                boolean change=age<0||(gate==null?!Arrays.equals(rgb,accepted):gate.observed(rgb,accepted));
                cost=System.nanoTime()-start;
                if(change) {
                    System.arraycopy(rgb,0,accepted,0,accepted.length);
                    action=motor.tick(rgb);
                    age=0;
                } else if(++age>=4) {
                    reset();
                    running=false;
                }
            }
            long duration=System.nanoTime()-start;
            writer.writeByte(age);
            PulseReplay.write(writer,action);
            writer.writeInt(Math.toIntExact(cost));
            writer.writeInt(Math.toIntExact(duration));
        }
    }

    static void replay(byte[][] images,byte[] rgb,int seg,int kind,int skin,boolean pause,
                       long seed,Observer[] agents,DataOutputStream out)throws IOException {
        for(Observer a:agents)a.reset();
        int[] schedule=RATE[kind];
        int index=seg*7,next=0,age=0,at=-1;
        for(int t=0;t<N;t++) {
            if(next==t) {
                int current=pause&&t>=START&&t<END?START-1:t;
                age=at>=0&&Arrays.equals(images[at],images[current])?age+1:0;
                at=current;
                next+=schedule[index++%schedule.length];
            } else age++;
            StillPairs.paint(rgb,images[at],skin,seed,t);
            int rotation=(seg+skin+kind+t)%agents.length;
            out.writeByte(age);
            out.writeByte(rotation);
            for(int i=0;i<agents.length;i++)agents[(i+rotation)%agents.length].tick(rgb,out);
        }
    }

    public static void main(String[] args)throws IOException {
        int frames=Integer.parseInt(args[0]),cap=Integer.parseInt(args[1]);
        long seed=Long.parseLong(args[2]);
        if(frames<N||frames>20000||cap<1||cap>frames/N)throw new IllegalArgumentException("frames");
        String[] plan=args[3].split(",");
        Observer[] agents={new Observer(null),new Observer("still"),new Observer("fleck")};
        byte[][] source=new byte[N][Delta.BYTES];
        byte[] rgb=new byte[Delta.BYTES];
        try(var in=new DataInputStream(new BufferedInputStream(System.in));
            var out=new DataOutputStream(new BufferedOutputStream(System.out))) {
            int count=0;
            for(int seg=0;seg<frames/N;seg++) {
                for(var im:source)in.readFully(im);
                if(seg!=count*(frames/N)/cap)continue;
                long overlay=seed+seg*773L;
                for(String cond:plan) {
                    String[] cols=cond.split("-");
                    replay(source,rgb,seg,Integer.parseInt(cols[0]),Integer.parseInt(cols[1]),
                        Integer.parseInt(cols[2])==STOP,overlay,agents,out);
                }
                count++;
            }
            if(count!=cap)throw new IOException("incomplete panels");
            for(int i=0;i<frames%N;i++)in.readFully(source[i]);
            if(in.read()!=-1)throw new IOException("trailing data");
        } finally {
            for(byte[] im:source)Arrays.fill(im,(byte)0);
            Arrays.fill(rgb,(byte)0);
            for(Observer a:agents)a.reset();
        }
    }
}
