package dev.shiro.motion;

/**
 * A single, optional, session-local calibration. Applied AFTER the angle
 * correction so the only possible changed output is removal of sprint.
 * The three scalar parameters are produced by bench.motion_sprint.
 */
final class SprintGate {
    private static final float BASE=-0.25224223732948303f;
    private static final float FORWARD=0.18638578057289124f;
    private static final float RELAX=0.5455197095870972f;

    static final class History {
        private int forward;
        private boolean ran;
        private float expected;

        // Called only by Controller.Lesson, after validation. Initial RGB has
        // no temporal context, but an explicit sprint on it must be respected.
        void observe(int keys, float probability, boolean cold) {
            ran |= (keys&32)!=0;
            if (cold) return;
            forward+=keys&1;
            expected+=probability;
        }

        void clear() { forward=0; ran=false; expected=0; }
        boolean cleared() { return forward==0 && !ran && expected==0; }
    }

    private float cut=Float.NEGATIVE_INFINITY;

    void arm(Controller.Lesson demo) {
        if (!demo.ready()) throw new IllegalStateException("incomplete lesson");
        History h=demo.gait;
        if (h.forward<0 || h.forward>=Controller.Lesson.FRAMES ||
                !Float.isFinite(h.expected) || h.expected<0 || h.expected>Controller.Lesson.FRAMES)
            throw new IllegalStateException("invalid history");
        cut=(h.ran || h.forward==0) ? Float.NEGATIVE_INFINITY :
                BASE+FORWARD*(float)Math.log1p(h.forward)-(h.expected<2f ? RELAX : 0f);
    }

    Controller.Decision screen(Controller controller, Controller.Decision d) {
        if (!d.sprint() || cleared()) return d;
        float score=controller.scores()[5]+controller.adjustment(5);
        if (!Float.isFinite(score)) throw new IllegalStateException("invalid decision");
        if (score>=cut) return d;
        return new Controller.Decision(d.forward(),d.back(),d.left(),d.right(),
                d.jump(),false,d.sneak(),d.pitchDelta(),d.yawDelta());
    }

    float threshold() { return cut; }
    void clear() { cut=Float.NEGATIVE_INFINITY; }
    boolean cleared() { return cut==Float.NEGATIVE_INFINITY; }
}
