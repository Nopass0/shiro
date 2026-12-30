package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;
import static org.lwjgl.opengl.GL30.*;

/** Four frozen artifacts, one GL target, no labels, variants selected in rotated order. */
public final class ImpulseCheck {
    private static final int N=PulseReplay.N, COUNT=4;
    private static final Controller.Decision IDLE=PulseMotion.Capture.RELEASE;

    private static final class Guard {
        private final Trial trial=new Trial();
        private float pitch,yaw;
        private Trial.View view(boolean stable) {
            return new Trial.View(this,this,this,Trial.Status.READY,stable,pitch,yaw,0,0);
        }
        Guard() {
            if(trial.arm(view(true),0)!=Trial.Status.READY)throw new AssertionError("arm");
        }
        int step(Controller.Decision proposal,int t,boolean stable) {
            var order=trial.commit(view(stable),proposal,t*FreshReplay.TICK+40_000_000L);
            if((order.keys() & ~PulseReplay.keys(proposal))!=0)throw new AssertionError("extra key");
            pitch=order.pitch();
            yaw=order.yaw();
            return order.keys();
        }
    }

    static void run(byte[][] frames,int window,int mode,DataOutputStream out,FreshReplay.Surface scene,
                    PulseMotion.Capture pulse,ImpulseMotion.Capture impulse)throws IOException {
        var sources=new ShiroMotion.Source[]{scene.old,scene.fresh,pulse,impulse};
        var decisions=new Controller.Decision[COUNT];
        int[] latency=new int[COUNT], pattern=PulseReplay.SCHEDULES[mode];
        var guards=new Guard[COUNT];
        Arrays.setAll(guards,j->new Guard());
        int next=0,shown=-1,cycle=window*7,age=-1,live=15;
        for(int t=0;t<N;t++){
            scene.at=t*FreshReplay.TICK;
            if(t==next){
                age=shown>=0&&Arrays.equals(frames[shown],frames[t])?age+1:0;
                shown=t;
                scene.upload(frames[t]);
                next+=pattern[cycle++%pattern.length];
            }else age++;
            for(int j=0;j<COUNT;j++){
                int i=(window+mode+t+j)%COUNT;
                decisions[i]=IDLE;
                latency[i]=0;
                if((live&(1<<i))==0)continue;
                long begin=System.nanoTime();
                var proposal=sources[i].next(scene.client);
                latency[i]=Math.toIntExact(System.nanoTime()-begin);
                if(proposal==null){
                    sources[i].clear();
                    live&=~(1<<i);
                }else decisions[i]=proposal;
            }
            if((live&14)!=0&&((live&14)!=14||age>=4))throw new AssertionError("freeze");
            for(int i=1;i<COUNT;i++){
                if((age>0||t==0)&&!decisions[i].equals(IDLE))throw new AssertionError("repeat");
                if(decisions[i].pitchDelta()!=decisions[1].pitchDelta()||
                        decisions[i].yawDelta()!=decisions[1].yawDelta())throw new AssertionError("turn");
            }
            int original=PulseReplay.keys(decisions[2]), adjusted=PulseReplay.keys(decisions[3]);
            if((original&~Trial.JUMP)!=(adjusted&~Trial.JUMP)||(adjusted&~original)!=0)
                throw new AssertionError("not a veto");
            out.writeByte(age);
            out.writeByte(live);
            for(int i=0;i<2;i++)PulseReplay.write(out,decisions[i]);
            out.writeByte(original);
            out.writeByte(adjusted);
            for(int i=0;i<COUNT;i++)
                out.writeByte((live&(1<<i))==0?0:guards[i].step(decisions[i],t,true));
            for(int ns:latency)out.writeInt(ns);
        }
        for(var source:sources)source.clear();
        if(!scene.fresh.cleared()||!pulse.cleared()||!impulse.cleared()||glGetError()!=GL_NO_ERROR)
            throw new AssertionError("cleanup");
    }

    // Replay *only* a fixed request mask through the original guard after all
    // predictions are complete. No controllers or RGB exist on this path.
    private static void probe(int n)throws IOException {
        try(var in=new DataInputStream(new BufferedInputStream(System.in));
            var out=new DataOutputStream(new BufferedOutputStream(System.out))){
            for(int i=0;i<n;i++){
                var guard=new Guard();
                for(int t=0;t<N;t++){
                    int m=in.readUnsignedByte();
                    if(m>3)throw new IllegalArgumentException("probe input");
                    var d=new Controller.Decision(false,false,false,false,(m&1)!=0,false,false,0,0);
                    out.writeByte(guard.step(d,t,(m&2)!=0)==Trial.JUMP?1:0);
                }
            }
            if(in.read()!=-1)throw new IOException("probe length");
        }
    }

    public static void main(String[] args)throws IOException{
        if(args.length!=2)throw new IllegalArgumentException("frames output");
        int n=Integer.parseInt(args[0]);
        if(args[1].equals("guard")){probe(n);return;}
        if(n<N||n>20000)throw new IllegalArgumentException("length");
        Offscreen.exercise(()->{
            byte[][] batch=new byte[N][PulseReplay.LEN];
            try(var in=new DataInputStream(new BufferedInputStream(System.in));
                var out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(args[1])));
                var scene=new FreshReplay.Surface()){
                var pulse=new PulseMotion.Capture(()->scene.at);
                var impulse=new ImpulseMotion.Capture(()->scene.at);
                pulse.initialize();
                impulse.initialize();
                for(int i=0;i<n/N;i++){
                    for(byte[] row:batch)in.readFully(row);
                    for(int k=0;k<PulseReplay.SCHEDULES.length;k++)run(batch,i,k,out,scene,pulse,impulse);
                }
                for(int i=0;i<n%N;i++)in.readFully(batch[i]);
                if(in.read()!=-1)throw new IOException("trailing video");
            }catch(IOException e){throw new UncheckedIOException(e);}
            finally{for(byte[] row:batch)Arrays.fill(row,(byte)0);}
        });
    }
}
