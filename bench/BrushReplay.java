package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;
import static dev.shiro.motion.PulseReplay.N;

/** RGB replay only. The policy sees neither evaluation labels nor game state. */
final class BrushReplay {
    private static final int OMIT=20, WIDTH=N+OMIT+N;
    private static final Controller.Decision IDLE=PulseReplay.OFF;

    private static final class Guard {
        final Trial t=new Trial();
        float pitch,yaw;

        Trial.View view() {
            return new Trial.View(t,t,t,Trial.Status.READY,true,pitch,yaw,0,0);
        }

        Guard() {
            if(t.arm(view(),0)!=Trial.Status.READY) throw new AssertionError("arm");
        }

        int key(Controller.Decision d,int index) {
            var order=t.commit(view(),d,index*50_000_000L+40_000_000L);
            pitch=order.pitch();
            yaw=order.yaw();
            return order.keys();
        }
    }

    private final Controller model=Controller.load();
    private final Drift original=Drift.load();
    private final BrushDrift copy=BrushDrift.load();
    private final Brush gate=Brush.load();
    private final float[] history=new float[91];

    private static boolean detail(byte[] rgb) {
        for(int i=3;i<rgb.length;i+=3)
            if(rgb[i]!=rgb[0] || rgb[i+1]!=rgb[1] || rgb[i+2]!=rgb[2]) return true;
        return false;
    }

    private void run(byte[][] rgb,int index,int mode,Controller.Lesson lesson,DataOutputStream out)
            throws IOException {
        int[] schedule=PulseReplay.SCHEDULES[mode];
        int next=0, shown=-1, age=-1, step=index*7;
        model.reset(); original.clear(); copy.clear(); gate.clear();
        if(lesson!=null) model.useLesson(lesson);
        if(!gate.cleared() || !original.cleared() || !copy.cleared())
            throw new AssertionError("carried state");
        Guard a=new Guard(), b=new Guard();
        boolean enabled=true;
        for(int t=0;t<N;t++) {
            if(t==next) {
                age=shown>=0 && Arrays.equals(rgb[shown],rgb[t]) ? age+1 : 0;
                shown=t;
                next+=schedule[step++%schedule.length];
            } else age++;
            if(enabled && (age>=4 || !detail(rgb[shown]))) {
                model.reset(); original.clear(); copy.clear(); gate.clear();
                enabled=false;
            }
            var raw=IDLE;
            var before=IDLE;
            var after=IDLE;
            int guard=0;
            long elapsed=0;
            if(enabled) {
                if(age==0) {
                    raw=model.tick(rgb[shown]);
                    before=original.fresh(model,raw);
                    var other=copy.fresh(model,raw);
                    if(!before.equals(other)) throw new AssertionError("baseline");
                    long start=System.nanoTime();
                    after=copy.filter(gate,other);
                    elapsed=System.nanoTime()-start;
                    if(!after.equals(before) && (PulseReplay.keys(before)!=0 ||
                            !after.equals(IDLE))) throw new AssertionError("new output");
                } else {
                    original.repeat(); copy.repeat();
                }
                guard=a.key(before,t);
                if(guard!=b.key(after,t)) throw new AssertionError("buttons");
            }
            out.writeByte(enabled ? age : -1);
            PulseReplay.write(out,raw);
            out.writeFloat(before.pitchDelta());
            out.writeFloat(before.yawDelta());
            out.writeFloat(after.pitchDelta());
            out.writeFloat(after.yawDelta());
            out.writeByte(guard);
            out.writeInt(Math.toIntExact(elapsed));
            if(enabled && age==0) {
                model.copyDrift(history,36);
                for(int i=0;i<29;i++) out.writeFloat(history[i]);
                for(int i=42;i<48;i++) out.writeFloat(history[i]);
            } else for(int i=0;i<35;i++) out.writeFloat(0f);
        }
        model.reset(); original.clear(); copy.clear(); gate.clear(); Arrays.fill(history,0);
        if(!gate.cleared()) throw new AssertionError("erase");
    }

    public static void main(String[] args) throws IOException {
        int count=Integer.parseInt(args[0]);
        boolean paired=args.length==2;
        if(count<N || count>20000 || args.length>2) throw new IllegalArgumentException();
        BrushReplay job=new BrushReplay();
        byte[][] rgb=new byte[N][PulseReplay.LEN];
        var lesson=new Controller.Lesson();
        int size=paired ? WIDTH:N;
        try(var in=new DataInputStream(new BufferedInputStream(System.in));
            var keys=paired ? new DataInputStream(new FileInputStream(args[1])) : null;
            var out=new DataOutputStream(new BufferedOutputStream(System.out))) {
            for(int i=0;i<count/size;i++) {
                if(paired) {
                    lesson.erase();job.model.reset();
                    for(int t=0;t<N;t++){
                        in.readFully(rgb[t]);
                        job.model.tick(rgb[t]);
                        job.model.teach(lesson,keys.readUnsignedByte());
                    }
                    if(!lesson.ready()) throw new AssertionError("missing lesson");
                    for(int t=0;t<OMIT;t++)in.readFully(rgb[t]);
                }
                for(byte[] frame:rgb)in.readFully(frame);
                for(int mode=0;mode<PulseReplay.SCHEDULES.length;mode++)
                    job.run(rgb,i,mode,paired ? lesson:null,out);
            }
            lesson.erase();
            if(paired && keys.read()!=-1) throw new AssertionError("extra keys");
            for(int i=0;i<count%size;i++)in.readFully(rgb[0]);
            if(in.read()!=-1) throw new AssertionError("extra frames");
        }
    }
}
