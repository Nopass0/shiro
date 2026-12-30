package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;
import static org.lwjgl.opengl.GL30.*;

/** Read one RGB texture at each timing step, from three separately packaged sources. */
public final class PulseCheck {
    private static final int N = PulseReplay.N;
    private static final int[][] GRID = PulseReplay.SCHEDULES;
    private static final Controller.Decision IDLE = PulseMotion.Capture.RELEASE;

    // Mechanical replay of the packaged Trial between a proposed and an
    // authorized key mask. Ground contact is assumed, never read from VPT.
    // Absolute rotation is fed back only to Trial, never to a policy.
    private static final class Guard {
        final Trial trial = new Trial();
        final Object session = new Object();
        float pitch, yaw;
        Trial.View view() {
            return new Trial.View(session,session,session,Trial.Status.READY,true,pitch,yaw,0,0);
        }
        Guard() {
            if (trial.arm(view(),0) != Trial.Status.READY) throw new AssertionError("arm");
        }
        int step(Controller.Decision decision, int tick) {
            long now = tick * FreshReplay.TICK + 40_000_000L;
            var order = trial.commit(view(),decision,now);
            pitch = order.pitch();
            yaw = order.yaw();
            return order.keys();
        }
    }

    private static void run(byte[][] batch, int window, int mode, DataOutputStream out,
                            FreshReplay.Surface scene, PulseMotion.Capture pulse) throws IOException {
        var sources = new ShiroMotion.Source[] {scene.old, scene.fresh, pulse};
        var actions = new Controller.Decision[3];
        var times = new int[3];
        Guard[] guards = {new Guard(), new Guard(), new Guard()};
        int next=0, shown=-1, age=-1, live=7, cycle=window*7;
        int[] steps=GRID[mode];
        for(int t=0;t<N;t++) {
            scene.at = t * FreshReplay.TICK;
            if (t == next) {
                age = shown >= 0 && Arrays.equals(batch[shown],batch[t]) ? age+1 : 0;
                shown=t;
                scene.upload(batch[t]);
                next+=steps[cycle++%steps.length];
            } else age++;
            for(int i=0;i<3;i++){
                int index=(window+mode+t+i)%3;
                int bit=1<<index;
                actions[index]=IDLE;
                times[index]=0;
                if((live&bit)==0)continue;
                var source=sources[index];
                long start=System.nanoTime();
                var d=source.next(scene.client);
                times[index]=Math.toIntExact(System.nanoTime()-start);
                if(d==null){
                    source.clear();
                    live &= ~bit;
                }else actions[index]=d;
            }
            if(((live>>1)&1)!=((live>>2)&1))throw new AssertionError("stop changed");
            if(age>=4 && (live&6)!=0)throw new AssertionError("failed to stop");
            if((age!=0||t==0)&&(!IDLE.equals(actions[1])||!IDLE.equals(actions[2])))
                throw new AssertionError("unexpected movement");
            if(actions[1].pitchDelta()!=actions[2].pitchDelta()||
                    actions[1].yawDelta()!=actions[2].yawDelta())
                throw new AssertionError("changed camera");
            out.writeByte(age);
            out.writeByte(live);
            for(int i=0;i<2;i++)PulseReplay.write(out,actions[i]);
            out.writeByte(PulseReplay.keys(actions[2]));
            for (int i=0; i<3; i++) {
                int allowed = (live & (1 << i)) == 0 ? 0 : guards[i].step(actions[i],t);
                if ((allowed & ~PulseReplay.keys(actions[i])) != 0)
                    throw new AssertionError("guard added a key");
                out.writeByte(allowed);
            }
            for(int value:times)out.writeInt(value);
        }
        for(var source:sources)source.clear();
        if(!scene.fresh.cleared()||!pulse.cleared()||glGetError()!=GL_NO_ERROR)
            throw new AssertionError("reset");
    }

    public static void main(String[] args) {
        if(args.length!=2)throw new IllegalArgumentException("frames output");
        int n=Integer.parseInt(args[0]);
        if(n<N || n>20000)throw new IllegalArgumentException("length");
        Offscreen.exercise(()->{
            byte[][] batch=new byte[N][PulseReplay.LEN];
            try (var in=new DataInputStream(new BufferedInputStream(System.in));
                 var out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(args[1])));
                 var scene=new FreshReplay.Surface()) {
                var pulse=new PulseMotion.Capture(()->scene.at);
                pulse.initialize();
                for(int i=0;i<n/N;i++){
                    for(byte[] f:batch)in.readFully(f);
                    for(int k=0;k<GRID.length;k++)run(batch,i,k,out,scene,pulse);
                }
                for(int i=0;i<n%N;i++)in.readFully(batch[i]);
                if(in.read()!=-1)throw new IOException("trailing frames");
            } catch(IOException failure){ throw new UncheckedIOException(failure); }
            finally { for(byte[] f:batch)Arrays.fill(f,(byte)0); }
        });
    }
}
