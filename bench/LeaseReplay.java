package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;

/** Exact-RGB repeat detection. A stale-pixel policy and a blind repeat get identical bytes. */
public final class LeaseReplay {
    static final long STEP = 50 * MotionLease.MS;
    private static void require(boolean x) {
        if (!x) throw new AssertionError();
    }

    static void invariant(Controller.Decision proposal, int previous, int age) {
        if (age > 0) {
            require((Cadence.bits(proposal) & ~previous) == 0);
            require(proposal.pitchDelta() == 0 && proposal.yawDelta() == 0);
        }
        if (age > 1) require(proposal.equals(MotionLease.IDLE));
    }

    // Exercise loss in a separate stream. Give the worker no reference to
    // a recovery frame until after it has cancelled the trial.
    static void faults(byte[] x, byte[] next, MotionLease lease) {
        for (int kind=0; kind<9; kind++) {
            require(lease.cleared());
            lease.arm();
            require(lease.next(true, x, STEP, 0) != null);
            Controller.Decision stopped;
            switch(kind) {
                case 0 -> stopped = lease.next(true, null, STEP*2, 127);
                case 1 -> stopped = lease.next(true, new byte[8], STEP*2, 127);
                case 2 -> stopped = lease.next(true, new byte[x.length], STEP*2, 127);
                case 3 -> stopped = lease.next(false, x, STEP*2, 127);
                case 4 -> stopped = lease.next(true, next, STEP-1, 127);
                case 5 -> stopped = lease.next(true, next, STEP*9, 127);
                case 6 -> stopped = lease.next(true, next, STEP*2, 128);
                case 7 -> {
                    require(lease.next(true,x,STEP+MotionLease.LIMIT+1,127).equals(MotionLease.IDLE));
                    stopped = lease.next(true,x,STEP+MotionLease.LOSS,127);
                }
                default -> {
                    require(lease.next(true,x,STEP*2,0).equals(MotionLease.IDLE));
                    require(lease.next(true,x,STEP*3,0).equals(MotionLease.IDLE));
                    require(lease.next(true,x,STEP*4,0).equals(MotionLease.IDLE));
                    stopped = lease.next(true,x,STEP*5,0);
                }
            }
            require(stopped == null && lease.cleared());
            require(lease.next(true,next,STEP*10,0)==null && lease.cleared());
        }
    }

    static void run(byte[][] frames, int index, int period, Controller repeat,
                    MotionLease lease, DataOutputStream out) throws IOException {
        repeat.reset();
        lease.arm();
        int next=0, shown=-1, cycle=0, accepted=0;
        boolean stopped=false;
        for (int t=0;t<Cadence.TICKS;t++) {
            if (t==next) {
                shown=t;
                next+=Cadence.interval(period,index,cycle++);
            }
            // Only the simulator knows shown. The adapter sees RGB and the wall clock.
            byte[] rgb=frames[shown];
            long a=System.nanoTime();
            var old=repeat.tick(rgb);
            long b=System.nanoTime();
            var active=lease.next(true,rgb,STEP*t,accepted);
            long c=System.nanoTime();
            if (stopped && active!=null) throw new AssertionError("unexpected resume");
            stopped=active==null;
            if (stopped) {
                require(lease.cleared());
                active=MotionLease.IDLE;
            }
            int age=lease.age();
            invariant(active,accepted,age);
            if (age==0) require(active.equals(lease.source()));
            accepted=Cadence.bits(active);
            out.writeInt(age);
            Cadence.write(out,old);
            Cadence.write(out,lease.source());
            Cadence.write(out,active);
            out.writeLong(b-a);
            out.writeLong(c-b);
        }
        lease.cancel();
        require(lease.cleared());
    }

    public static void main(String[] args) throws Exception {
        if (args.length!=2) throw new IllegalArgumentException("weights frames");
        int n=Integer.parseInt(args[1]);
        if (n<160 || n>20000) throw new IllegalArgumentException("frames");
        var lease=new MotionLease(args[0]);
        Controller repeat=Controller.load();
        byte[][] frames=new byte[Cadence.TICKS][Cadence.PIXELS];
        try (var in=new DataInputStream(new BufferedInputStream(System.in));
             var out=new DataOutputStream(new BufferedOutputStream(System.out))) {
            for(int i=0;i<n/Cadence.TICKS;i++) {
                for(var rgb:frames) in.readFully(rgb);
                for(int period:Cadence.PERIOD) run(frames,i,period,repeat,lease,out);
                int s=0;
                while(s<frames.length && !hasDetail(frames[s])) s++;
                if (s==frames.length) throw new IOException("no valid image for dropout trials");
                faults(frames[s],frames[(s+1)%Cadence.TICKS],lease);
            }
            for(int i=0;i<n%Cadence.TICKS;i++) in.readFully(frames[i]);
            if(in.read()!=-1) throw new IOException("trailing frames");
        } finally {
            for(var f:frames) Arrays.fill(f,(byte)0);
            lease.cancel();
            repeat.reset();
        }
    }

    private static boolean hasDetail(byte[] image) {
        for(int j=3;j<image.length;j++) if(image[j]!=image[j%3]) return true;
        return false;
    }
}
