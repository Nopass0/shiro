package dev.shiro.motion;

import dev.shiro.motion.Controller.Decision;
import dev.shiro.motion.Trial.Order;
import dev.shiro.motion.Trial.Status;
import dev.shiro.motion.Trial.View;

/** Integration audit with the packaged Trial. No Minecraft classes or keyboard. */
public final class LeaseTrial {
    static final Object WORLD=new Object(), SERVER=new Object(), PLAYER=new Object();
    static final long STEP=50 * MotionLease.MS;

    static void require(boolean ok, String error) {
        if (!ok) throw new AssertionError(error);
    }

    static View camera(float pitch,float yaw,boolean ground) {
        return new View(SERVER,WORLD,PLAYER,Status.READY,ground,pitch,yaw,0,0);
    }

    static int style;
    static byte[] image(byte[] rgb,int tick) {
        // Ground-plane optical flow with virtual objects at several depths.
        double speed=.08 + (style%4)*.13;
        double camera=style%2==0 ? 0: .4*Math.sin(.15*tick);
        int n=0;
        for(int y=0;y<72;y++) for(int x=0;x<128;x++) {
            double dy=y-25.5, dx=x-63.5;
            double z=100/(Math.abs(dy)+1);
            boolean wall=Math.abs(dx)>1.2*Math.abs(dy)+7;
            if(wall) z=130/(Math.abs(dx)+1);
            int u=(int)Math.floor(((wall?dy:dx)*z/48 + camera)*3);
            int v=(int)Math.floor((z+speed*tick)*3);
            int hash=(u*1234567 ^ v*7654321)*1103515245;
            int shade=60+(hash>>>25);
            boolean sky=!wall && y<26;
            rgb[n++]=(byte)(sky?110:wall?shade:shade/2);
            rgb[n++]=(byte)(sky?175:wall?shade*2/3:shade);
            rgb[n++]=(byte)(sky?225:shade/3);
        }
        return rgb;
    }

    static void masks() {
        // All accepted sets, including disallowed combinations. In particular a
        // jump refused on the ground must not appear a tick later in the air.
        for(int mask=0;mask<128;mask++) {
            Decision d=new Decision((mask & 1)>0,(mask & 2)>0,(mask & 4)>0,(mask & 8)>0,
                (mask & 16)>0,(mask & 32)>0,(mask & 64)>0,3,8);
            for(int applied=0;applied<128;applied++) {
                Decision accepted=MotionLease.restrict(d,applied);
                int wanted=mask&applied;
                if((wanted&1)==0) wanted&=~32;
                require(Cadence.bits(accepted)==wanted,"key changed");
                require(accepted.pitchDelta()==0 && accepted.yawDelta()==0,"angle repeated");
            }
        }

        Trial trial=new Trial();
        var v=camera(0,0,true);
        trial.arm(v,0);
        for(int i=1;i<9;i++) trial.commit(v,MotionLease.IDLE,STEP*i);
        // Request while airborne. Reusing this proposal unfiltered at landing
        // could trigger the jump on a frame in which it was never authorized.
        var leap=new Decision(true,false,false,false,true,false,false,0,0);
        Order flight=trial.commit(camera(0,0,false),leap,STEP*9);
        require(flight.keys()==1,"airborne jump accepted");
        var stale=MotionLease.restrict(leap,flight.keys());
        Order landed=trial.commit(v,stale,STEP*10);
        require(landed.keys()==1,"stale jump on landing");
        Order fresh=trial.commit(v,leap,STEP*11);
        require(fresh.keys()==17,"fresh jump ignored");
    }

    static int episode(MotionLease lease,int period,int interrupt) {
        Trial trial=new Trial();
        View before=camera(0,0,true);
        require(trial.arm(before,0)==Status.READY,"arm");
        lease.arm();
        int mask=0,held=0;
        byte[] rgb=new byte[Cadence.PIXELS];
        for(int i=1;i<Trial.MAX_TICKS;i++) {
            long now=i*STEP;
            if((i-1)%period==0) image(rgb,i);
            if(i==interrupt) before=camera(before.pitch(),before.yaw()+1,true);
            Status status=trial.check(before,now);
            Decision proposed=lease.next(status==Status.READY,rgb,now,mask);
            if(status!=Status.READY || proposed==null) {
                if (i==interrupt) require(status==Status.MANUAL,"manual input lost");
                else require(period>4 && i==5,"early cancel");
                require(proposed==null && lease.cleared(),"not cancelled");
                require(lease.next(true,image(rgb,i+1),now+STEP,0)==null,"unexpected restart");
                trial.clear();
                return held;
            }
            Order order=trial.commit(before,proposed,now);
            if(lease.age()>0) {
                require(order.pitch()==before.pitch() && order.yaw()==before.yaw(),"stale rotation");
                require((order.keys()&~mask)==0,"stale key");
                if(lease.age()>=2) require(order.keys()==0,"deadline");
                if(order.keys()!=0) held++;
            }
            mask=order.keys();
            before=camera(order.pitch(),order.yaw(),i%7!=0);
        }
        require(trial.check(before,Trial.MAX_TIME)==Status.DONE,"duration");
        lease.cancel();
        trial.clear();
        return held;
    }

    public static void main(String[] argv) throws Exception {
        masks();
        var lease=new MotionLease(argv[0]);
        int held=0;
        for(int period: new int[]{1,2,3,4,5}) {
            held+=episode(lease,period,-1);
            for(int intercept=1;intercept<=4;intercept++) episode(lease,period,intercept);
        }
        for(style=1;style<4;style++) {
            for(int period: new int[]{2,3,4}) held+=episode(lease,period,-1);
        }
        require(held>0,"vacuous movement test");
        System.out.println("Trial cases 34, mask pairs 16384, retained active ticks "+held);
    }
}
