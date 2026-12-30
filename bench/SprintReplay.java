package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;
import static dev.shiro.motion.PulseReplay.N;
import static dev.shiro.motion.PulseReplay.OFF;
import static dev.shiro.motion.PulseReplay.keys;
import static org.lwjgl.opengl.GL30.*;

/**
 * Packaged old/new captures plus an independent reference for the sprint
 * margin. The only labels passed are the seven allowed demonstration keys
 * in non-overlapping intervals strictly preceding the paired test windows.
 */
public final class SprintReplay {
    private static final int GAP=20, PAIR=2*N+GAP;
    private static final long STEP=FreshReplay.TICK;

    private static final class Guard {
        private final Trial trial=new Trial();
        private float pitch,yaw;
        private Trial.View view(){
            return new Trial.View(trial,trial,trial,Trial.Status.READY,true,pitch,yaw,0,0);
        }
        Guard(){
            if(trial.arm(view(),0)!=Trial.Status.READY) throw new AssertionError("arming");
        }
        int commit(Controller.Decision d,long at) {
            var order=trial.commit(view(),d,at+40_000_000L);
            pitch=order.pitch();
            yaw=order.yaw();
            return order.keys();
        }
    }

    private static void run(byte[][] rgb, int index, int mode, FreshReplay.Surface surface,
                            DriftMotion.Capture baseline, SprintMotion.Capture candidate,
                            Controller ref, Controller.Lesson lesson, float mass, DataOutputStream out)
                            throws IOException {
        if (lesson!=null) {
            baseline.useLesson(lesson);
            candidate.useLesson(lesson);
            ref.useLesson(lesson);
        }
        Guard left=new Guard(),right=new Guard();
        int[] schedule=PulseReplay.SCHEDULES[mode];
        int next=0,cycle=index*7,shown=-1,age=-1;
        boolean live=true;
        for(int t=0;t<N;t++) {
            surface.at=t*STEP;
            if(t==next) {
                age=shown>=0&&Arrays.equals(rgb[t],rgb[shown]) ? age+1 : 0;
                shown=t;
                surface.upload(rgb[t]);
                next+=schedule[cycle++%schedule.length];
            } else age++;
            var first=OFF;
            var second=OFF;
            float score=0;
            int older=0,newer=0,l=0,r=0;
            if(live) {
                boolean swap=((index+mode+t)&1)!=0;
                ShiroMotion.Source a=swap ? candidate : baseline;
                ShiroMotion.Source b=swap ? baseline : candidate;
                long start=System.nanoTime();
                var one=a.next(surface.client);
                long middle=System.nanoTime();
                var two=b.next(surface.client);
                long end=System.nanoTime();
                older=Math.toIntExact(swap ? end-middle : middle-start);
                newer=Math.toIntExact(swap ? middle-start : end-middle);
                if((one==null)!=(two==null)) throw new AssertionError("stop");
                if(one==null) {
                    live=false;
                    baseline.clear();
                    candidate.clear();
                } else {
                    first=swap ? two : one;
                    second=swap ? one : two;
                    if(age>=4) throw new AssertionError("timeout");
                    if((t==0||age>0)&&(!OFF.equals(first)||!OFF.equals(second))) throw new AssertionError("duplicate");
                    if(age==0) {
                        if(keys(ref.tick(rgb[t]))!=keys(first)) throw new AssertionError("reference keys");
                        score=ref.scores()[5]+ref.adjustment(5);
                    }
                    if(first.pitchDelta()!=second.pitchDelta() || first.yawDelta()!=second.yawDelta())
                        throw new AssertionError("camera");
                    l=left.commit(first,surface.at);
                    r=right.commit(second,surface.at);
                    if((keys(first)^keys(second))!=(l^r) || ((l^r)!=0 && (lesson==null || (l^r)!=32 || (r&32)!=0)))
                        throw new AssertionError("unpermitted action");
                }
            }
            out.writeByte(live?age:-1);
            out.writeByte(keys(first));
            out.writeByte(l);
            out.writeByte(r);
            out.writeFloat(first.pitchDelta());
            out.writeFloat(first.yawDelta());
            out.writeFloat(score);
            out.writeFloat(mass);
            out.writeInt(older);
            out.writeInt(newer);
        }
        baseline.clear();
        candidate.clear();
        ref.reset();
        if(!baseline.cleared()||!candidate.cleared()||glGetError()!=GL_NO_ERROR)
            throw new AssertionError("uncleared state");
    }

    private static void benchmark(int frames,String output,String support) throws IOException {
        byte[][] rgb=new byte[N][PulseReplay.LEN];
        byte[] buttons=new byte[N];
        Controller teacher=Controller.load(),ref=Controller.load();
        try(var in=new DataInputStream(new BufferedInputStream(System.in));
            var train=new DataInputStream(new FileInputStream(support));
            var out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(output)));
            var surface=new FreshReplay.Surface()) {
            var baseline=new DriftMotion.Capture(()->surface.at);
            var candidate=new SprintMotion.Capture(()->surface.at);
            baseline.initialize();
            candidate.initialize();
            for(int row=0;row<frames/PAIR;row++) {
                var lesson=new Controller.Lesson();
                train.readFully(buttons);
                float mass=0;
                for(int t=0;t<N;t++) {
                    in.readFully(rgb[0]);
                    teacher.tick(rgb[0]);
                    if(t!=0) mass+=1f/(1f+(float)Math.exp(-teacher.scores()[5]));
                    teacher.teach(lesson,buttons[t]&255);
                }
                if(!lesson.ready()) throw new AssertionError("partial support");
                teacher.reset();
                Arrays.fill(buttons,(byte)0);
                for(int t=0;t<GAP;t++) in.readFully(rgb[0]);
                for(byte[] frame:rgb) in.readFully(frame);
                for(int mode=0;mode<PulseReplay.SCHEDULES.length;mode++) {
                    run(rgb,row,mode,surface,baseline,candidate,ref,null,0,out);
                    run(rgb,row,mode,surface,baseline,candidate,ref,lesson,mass,out);
                }
                lesson.erase();
                if(!lesson.gait.cleared()||lesson.ready()) throw new AssertionError("retention");
            }
            for(int i=0;i<frames%PAIR;i++) in.readFully(rgb[0]);
            if(in.read()!=-1 || train.read()!=-1) throw new IOException("alignment");
        } finally {
            teacher.reset();
            ref.reset();
            Arrays.fill(buttons,(byte)0);
            for(byte[] frame:rgb) Arrays.fill(frame,(byte)0);
        }
    }

    public static void main(String[] args) {
        if(args.length!=3) throw new IllegalArgumentException("frames output support");
        int frames=Integer.parseInt(args[0]);
        if(frames<PAIR||frames>20000) throw new IllegalArgumentException("length");
        Offscreen.exercise(()->{
            try { benchmark(frames,args[1],args[2]); }
            catch(IOException ex) { throw new UncheckedIOException(ex); }
        });
    }
}
