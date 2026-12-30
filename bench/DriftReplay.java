package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;
import static dev.shiro.motion.PulseReplay.N;
import static org.lwjgl.opengl.GL30.*;

/**
 * Run the real, packaged RGB sources on the same texture, alternating order.
 * The primary process gets frames only. An optional, independent process can
 * load seven-key demonstrations for strictly earlier, disjoint intervals.
 */
public final class DriftReplay {
    private static final int GAP = 20, PAIR = 2*N+GAP;
    private static final Controller.Decision IDLE = FreshMotion.Capture.RELEASE;
    private static final long STEP = FreshReplay.TICK;

    private static final class Guard {
        private final Trial trial = new Trial();
        private float pitch, yaw;

        private Trial.View view() {
            return new Trial.View(trial,trial,trial,Trial.Status.READY,true,pitch,yaw,0,0);
        }

        Guard() {
            if (trial.arm(view(),0)!=Trial.Status.READY) throw new AssertionError("arming");
        }

        int commit(Controller.Decision plan, long when) {
            var order = trial.commit(view(),plan,when+40_000_000L);
            pitch=order.pitch();
            yaw=order.yaw();
            return order.keys();
        }
    }

    private static int direction(float angle) {
        return Math.abs(angle)<.75f ? 0 : angle<0 ? -1 : 1;
    }

    private static void bounded(float old, float value) {
        if (!Float.isFinite(value) || Math.abs(value)>Math.abs(old) || old*value<0)
            throw new AssertionError("unbounded angle");
    }

    private static void run(byte[][] rgb,int index,int mode,FreshReplay.Surface surface,
                            DriftMotion.Capture model,Controller.Lesson lesson,
                            DataOutputStream out) throws IOException {
        ShiroMotion.Source base=surface.fresh;
        if (lesson!=null) {
            base.useLesson(lesson);
            model.useLesson(lesson);
        }
        Guard left=new Guard(), right=new Guard();
        int[] schedule=PulseReplay.SCHEDULES[mode];
        int next=0, cycle=index*7, shown=-1, age=-1;
        boolean live=true;
        for (int t=0; t<N; t++) {
            surface.at=t*STEP;
            if (t==next) {
                age=shown>=0 && Arrays.equals(rgb[t],rgb[shown]) ? age+1 : 0;
                shown=t;
                surface.upload(rgb[t]);
                next+=schedule[cycle++%schedule.length];
            } else age++;
            var first=IDLE;
            var second=IDLE;
            int keys=0,older=0,newer=0;
            if (live) {
                boolean swap=((index+mode+t)&1)!=0;
                ShiroMotion.Source a=swap ? model : base;
                ShiroMotion.Source b=swap ? base : model;
                long start=System.nanoTime();
                var one=a.next(surface.client);
                long middle=System.nanoTime();
                var two=b.next(surface.client);
                long end=System.nanoTime();
                older=Math.toIntExact(swap ? end-middle : middle-start);
                newer=Math.toIntExact(swap ? middle-start : end-middle);
                if ((one==null)!=(two==null)) throw new AssertionError("stop mismatch");
                if (one==null) {
                    live=false;
                    base.clear();
                    model.clear();
                } else {
                    first=swap ? two : one;
                    second=swap ? one : two;
                    if (age>=4) throw new AssertionError("late stop");
                    if ((t==0 || age>0) && (!IDLE.equals(first) || !IDLE.equals(second)))
                        throw new AssertionError("duplicate action");
                    if (PulseReplay.keys(first)!=PulseReplay.keys(second)
                        || direction(first.yawDelta())!=direction(second.yawDelta()))
                        throw new AssertionError("new action");
                    bounded(first.pitchDelta(),second.pitchDelta());
                    bounded(first.yawDelta(),second.yawDelta());
                    keys=left.commit(first,surface.at);
                    if (keys!=right.commit(second,surface.at)) throw new AssertionError("guard");
                }
            }
            out.writeByte(live ? age : -1);
            PulseReplay.write(out,first);
            out.writeFloat(second.pitchDelta());
            out.writeFloat(second.yawDelta());
            out.writeByte(keys);
            out.writeInt(older);
            out.writeInt(newer);
        }
        base.clear();
        model.clear();
        if (!surface.fresh.cleared() || !model.cleared() || glGetError()!=GL_NO_ERROR)
            throw new AssertionError("cleanup");
    }

    private static void benchmark(int frames,String output,String support) throws IOException {
        byte[][] rgb=new byte[N][PulseReplay.LEN];
        byte[] buttons=new byte[N];
        Controller teacher=Controller.load();
        try (var in=new DataInputStream(new BufferedInputStream(System.in));
             var train=support==null ? null : new DataInputStream(new FileInputStream(support));
             var out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(output)));
             var surface=new FreshReplay.Surface()) {
            var model=new DriftMotion.Capture(()->surface.at);
            model.initialize();
            int length=train==null ? N : PAIR;
            for (int row=0; row<frames/length; row++) {
                Controller.Lesson lesson=null;
                if (train!=null) {
                    lesson=new Controller.Lesson();
                    train.readFully(buttons);
                    teacher.reset();
                    for (int t=0; t<N; t++) {
                        in.readFully(rgb[0]);
                        teacher.tick(rgb[0]);
                        teacher.teach(lesson,buttons[t]&255);
                    }
                    if (!lesson.ready()) throw new AssertionError("partial support");
                    teacher.reset();
                    Arrays.fill(buttons,(byte)0);
                    for (int t=0; t<GAP; t++) in.readFully(rgb[0]);
                }
                for (byte[] frame:rgb) in.readFully(frame);
                // In a real trial a lesson is consumed once. Here the same
                // isolated query is counterfactually replayed at each rate.
                for (int mode=0; mode<PulseReplay.SCHEDULES.length; mode++) {
                    if (lesson!=null) run(rgb,row,mode,surface,model,null,out);
                    run(rgb,row,mode,surface,model,lesson,out);
                }
                if (lesson!=null) lesson.erase();
            }
            for (int tail=0; tail<frames%length; tail++) in.readFully(rgb[0]);
            if (in.read()!=-1 || (train!=null && train.read()!=-1)) throw new IOException("tail");
        } finally {
            teacher.reset();
            Arrays.fill(buttons,(byte)0);
            for(byte[] frame:rgb) Arrays.fill(frame,(byte)0);
        }
    }

    public static void main(String[] args) {
        if(args.length!=2 && args.length!=3) throw new IllegalArgumentException("frames output [support]");
        int frames=Integer.parseInt(args[0]);
        if(frames<(args.length==3 ? PAIR : N) || frames>20000) throw new IllegalArgumentException("length");
        Offscreen.exercise(()->{
            try { benchmark(frames,args[1],args.length==3?args[2]:null); }
            catch (IOException error) { throw new UncheckedIOException(error); }
        });
    }
}
