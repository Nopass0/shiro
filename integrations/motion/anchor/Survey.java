package dev.shiro.motion;

import static dev.shiro.motion.Anchor.*;
import static java.lang.Math.*;

/**
 * Simulation only. The lab controls the camera of the generated observatory.
 * The read-only game bookmark never sees this class or these controls.
 */
final class Survey {
    static final int TICKS=80;
    static final int[] GAPS={1,2,4,0,5};
    private static final int[] ORDER={1,2,1,4,1,1,3,1,4,2,4,1,2};
    enum Mode { OFF, SEARCH, LEARNED }
    enum State { START, FOLLOW, WAIT, LOST, NO_FRAME, MANUAL, END }
    enum Event { SWEEP, COVER, TWIN, STOP, FREEZE, BLANK }
    final Studio scene;
    final Studio.Pose pose;
    final Mode mode;
    final Event event;
    final int gap;
    final double gain;
    final Anchor anchor;
    final int shift;
    final byte[] rgb=new byte[N];
    private final byte[] mirror=new byte[N];
    private final double yaw,pitch,gx,gy,turn;
    private int due, fresh=-1;
    private double correctionX,correctionY;
    int tick=-1;
    int decisions, useful, misses, commands,worse,rivals,fired,lastFired=-1;
    long spent;
    private long start;
    float x,y,confidence;
    double px,py,error,endError,wx,wy;
    boolean present, paired;
    State state=State.START;

    Survey(Studio scene, Anchor anchor, int gap, double gain, Mode mode, Event event) {
        this.scene=scene;
        this.anchor=anchor;
        anchor.clear();
        pose=scene.origin();
        this.mode=mode;
        this.event=event;
        this.gap=gap;
        this.gain=gain;
        yaw=pose.yaw;
        pitch=pose.pitch;
        var r=new java.util.SplittableRandom(scene.seed+3_000_000);
        shift=r.nextInt(ORDER.length);
        gx=r.nextBoolean()?1:-1;
        gy=r.nextBoolean()?1:-1;
        turn=r.nextDouble(.09,.24);
    }
    static double clip(double x,double max) {return max(-max,min(max,x));}
    private boolean stopped(){
        return state==State.LOST||state==State.NO_FRAME||state==State.MANUAL||state==State.END;
    }
    private void drift() {
        double k=tick/20.0;
        // Shared player input: lateral walk, head bob, sudden camera perturbation.
        pose.x=scene.bx+gx*(.33*sin(2.1*k)+.13*sin(5.3*k));
        pose.y=scene.by+gy*(.12*sin(3*k)+.035*sin(9*k));
        pose.z=scene.normal+.24*sin(1.85*k);
        wx=yaw+gx*turn*(.44*sin(2.2*k)+.35*sin(1.0*k)+(tick>=23?.86:0)-(tick>=51?1.25:0));
        wy=pitch+gy*(.077*sin(2.6*k)+(tick>=19?.068:0)-(tick>=46?.105:0));
        pose.yaw=wx+correctionX;
        pose.pitch=wy+correctionY;
    }
    void stop(State state) {
        anchor.clear();
        this.state=state;
        x=y=confidence=0;
    }
    private static void patch(byte[] image,int x,int y,int w,int h,byte[] src,int sx,int sy) {
        for(int j=0;j<h;j++)
            System.arraycopy(src,3*((sy+j)*W+sx),image,3*((y+j)*W+x),w*3);
    }
    void tick() {
        tick++;
        if(tick>=TICKS)throw new IllegalStateException("End of survey");
        drift();
        var truth=scene.project(pose);
        px=truth.x; py=truth.y;
        error=hypot(px,py);
        endError=error;
        present=tick>=due && (event!=Event.FREEZE || tick<20);
        if(present) {
            due=tick+(gap==0?ORDER[(shift+tick)%ORDER.length]:gap);
        }
        if(present||event!=Event.FREEZE)
            scene.render(pose,rgb,(int)(4*sin(tick*.07)),tick+1,true);
        if(tick==0) System.arraycopy(rgb,0,mirror,0,N);
        if(event==Event.BLANK) scene.blanket(rgb);
        if(tick>=20) {
            if(event==Event.COVER) patch(rgb,CX-19,CY-17,39,35,rgb,2,3);
            if(event==Event.TWIN) {
                for(int sign:new int[]{-1,1})
                    patch(rgb,CX-10+sign*12,CY-10,21,21,mirror,CX-10,CY-10);
            }
        }
        paired=false;
        if(stopped()||mode==Mode.OFF) return;
        if(event==Event.STOP && tick==20) {stop(State.MANUAL);return;}
        if(tick>0 && tick-fresh>4) {stop(State.NO_FRAME);return;}
        if(!present) {state=State.WAIT; x=y=0; confidence=0;return;}
        fresh=tick;
        start=System.nanoTime();
        if(tick==0)anchor.mark(rgb);
        anchor.measure(rgb);
        spent=System.nanoTime()-start;
        paired=true;
        decisions++;
        if((mode==Mode.LEARNED&&!anchor.confident()) || !anchor.distinctive()) {
            stop(State.LOST);return;
        }
        x=anchor.x();y=anchor.y();confidence=anchor.confidence();
        state=State.FOLLOW;
        if(tick>0) {
            boolean clear=tick<20 || (event!=Event.COVER && event!=Event.TWIN);
            if(clear && hypot(px-x,py-y)<=1.75)useful++;
            else misses++;
        }
        if(tick>=20 && (event!=Event.SWEEP))rivals++;
        if(tick>0 && hypot(x,y)>.65) {
            double correction=0.87*gain;
            double rx=clip(atan(x/50)*correction,.11);
            double ry=clip(atan(y/50)*correction,.09);
            correctionX+=rx;correctionY+=ry;
            commands++;lastFired=tick;
            if(event!=Event.SWEEP&&tick>=20)fired++;
            pose.yaw+=rx;pose.pitch+=ry;
            var result=scene.project(pose);
            endError=hypot(result.x,result.y);
            if(endError>error+.2)worse++;
        }
    }
}
