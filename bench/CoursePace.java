package dev.shiro.motion;

import java.util.function.LongSupplier;
import net.minecraft.class_310;

import static dev.shiro.motion.MotionCourse.*;

/**
 * Causal motor correction for the same sealed gate weights, isolated scene only.
 * Uses time since previous fresh texture, not any future capture schedule or map.
 * Does not change control admission, frame rejection, cancellation or key gating.
 */
final class CoursePace implements ShiroMotion.Source {
    final CourseBrain brain;
    final int mode;
    long edge,last;
    int history,request;
    CoursePace(CourseBrain.Net net, LongSupplier clock, int mode) {
        brain=new CourseBrain(net,clock);
        this.mode=mode;
    }
    @Override public void initialize() { brain.initialize(); }
    @Override public void clear() {
        brain.clear();edge=last=0;history=request=0;
    }
    @Override public void observe(Controller.Lesson lesson,int mask) { throw new AssertionError(); }
    @Override public void useLesson(Controller.Lesson lesson) { throw new AssertionError(); }
    @Override public Controller.Decision next(class_310 client) {
        var game=client.method_1522();
        if(game.field_1480!=W||game.field_1477!=H)return null;
        if(brain.pixels==null)brain.pixels=new GamePixels();
        try {
            return predict(brain.pixels.read(game.field_1476,game.method_30277(),W,H));
        } finally { brain.pixels.erase(); }
    }
    Controller.Decision predict(byte[] rgb) {
        int prior=brain.state.steps,delay=brain.state.delay;
        Controller.Decision d=brain.predict(rgb);
        if(d==null || prior==brain.state.steps)return d;
        long time=brain.lastSeen;
        if(prior==0)edge=time;
        int gap=prior==0?1:(int)Math.min(4,Math.max(1,(time-last+STEP/2)/STEP));
        int tick=(int)((time-edge+STEP/2)/STEP+1);
        last=time;
        history=((history<<gap)|1)&255;
        int count=Integer.bitCount(history);
        int width=Math.min(8,tick);
        boolean sparse=width>=3 && count*8<7*width;
        boolean slow=width>=6 && count*3<=width;
        boolean leap=d.jump();
        boolean lateral=d.left()||d.right();
        if(sparse) {
            boolean steer=mode!=2;
            boolean pulse=mode!=1;
            float min=slow?1.20f:.85f;
            if(steer && Math.abs(brain.out[2])<min)lateral=false;
            // On the ground, one input followed by idle loses speed rapidly.
            // A well-timed jump carries confirmed momentum through a sparse area.
            if(pulse && tick>=9 && tick-request>=12 &&
                    (slow || brain.state.x[38]<.68f)) leap=true;
        }
        if(leap && tick>=9 && tick-request>=12)request=tick;
        var action=new Controller.Decision(d.forward(),d.back(),lateral&&d.left(),lateral&&d.right(),
                                         leap,d.sprint(),d.sneak(),d.pitchDelta(),d.yawDelta());
        brain.state.side=action.right()?1:action.left()?-1:0;
        brain.state.delay=leap?0:Math.min(32,delay+1);
        return action;
    }
}
