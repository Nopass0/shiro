package dev.shiro.motion;

/** Session-level invariants. Synthetic inputs, no game files, no real input. */
public final class SprintTest {
    static void check(boolean ok,String message) {
        if(!ok) throw new AssertionError(message);
    }

    static void trial() {
        final long tick=SprintPixels.STEP;
        try(var g=new SprintPixels.Scene()) {
            g.pattern(4);
            g.options.demo.push();
            g.begin(tick);
            g.release();
            g.options.demo.down=false;
            check(g.worker.watching(),"explicit lesson");
            for(int i=0;i<160;i++) {
                g.options.move[0].down=true;
                g.begin(tick);
                check(!g.worker.active() && g.options.down()==1 && g.player.turns==0,"acted during demonstration");
                g.options.move[0].down=false;
                g.release();
            }
            check(g.worker.learned() && g.capture.cleared(),"pending lesson");
            g.toggle.push();
            g.begin(tick);
            g.release();
            g.toggle.down=false;
            check(g.worker.active() && !g.worker.learned() && !g.capture.cleared(),"active filter");
            g.pattern(1);
            g.begin(tick);
            g.release();
            g.mouse.x++;
            g.begin(tick);
            g.release();
            g.stopCheck();
            g.automatic();
        }
    }

    static void state() {
        var gate=new SprintGate();
        var lesson=new Controller.Lesson();
        try {
            gate.arm(lesson);
            throw new AssertionError("accepted partial lesson");
        } catch(IllegalStateException ok) { }
        for(int mask:new int[]{0,1,32,33,65}) {
            for(float logit:new float[]{-10f,0f,9f}) {
                float[] scores=new float[7];
                scores[5]=logit;
                for(int i=0;i<160;i++) lesson.observe(scores,mask);
                gate.arm(lesson);
                boolean disabled=(mask&1)==0 || (mask&32)!=0;
                check(gate.cleared()==disabled,"eligibility");
                if(!disabled) {
                    double threshold=-0.25224223732948303+
                            0.18638578057289124*Math.log1p(159)-
                            (logit<0?0.5455197095870972:0);
                    check(Math.abs(gate.threshold()-threshold)<1e-5,"wrong threshold");
                }
                lesson.erase();
                check(lesson.gait.cleared() && !lesson.ready(),"retained demonstration");
                check(gate.cleared()==disabled,"premature reset");
                gate.clear();
                check(gate.cleared(),"uncleared filter");
            }
        }
        for(int i=0;i<160;i++) lesson.observe(new float[7],i==0?32:1);
        gate.arm(lesson);
        check(gate.cleared(),"sprint on arming frame");
        lesson.erase();
    }

    public static void main(String[] args) {
        state();
        Offscreen.exercise(SprintTest::trial);
        System.out.println("Sprint calibration, first-tick exemption, demonstration, handoff and clean restart passed");
    }
}
