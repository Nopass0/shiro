package dev.shiro.motion;

import java.util.Arrays;
import dev.shiro.motion.Controller.Decision;
import dev.shiro.motion.Trial.Status;
import dev.shiro.motion.Trial.View;

/** Offline policy and clock checks. Uses the actual bundled model on generated frames. */
public final class Replay {
    private static final Decision IDLE = new Decision(false, false, false, false,
        false, false, false, 0, 0);
    private static final long TICK = 50_000_000L;
    private static final Object SERVER = new Object(), WORLD = new Object(), PLAYER = new Object();
    private static final View V = new View(SERVER, WORLD, PLAYER, Status.READY, true, 0, 0, 4, 5);

    private static void require(boolean value, String error) {
        if (!value) throw new AssertionError(error);
    }

    private static void sample(byte[] rgb, int tick) {
        int i = 0;
        for (int y = 0; y < 72; y++) for (int x = 0; x < 128; x++) {
            rgb[i++] = (byte) ((x + tick * 2) * 7);
            rgb[i++] = (byte) (((x ^ y) + tick) * 5);
            rgb[i++] = (byte) ((y + tick) * 3);
        }
    }

    private static void model() {
        var controller = Controller.load();
        var saved = new Decision[256];
        var latency = new long[saved.length];
        byte[] rgb = new byte[128 * 72 * 3];
        for (int run = 0; run < 2; run++) {
            if (run > 0) controller.reset();
            for (int i = 0; i < saved.length; i++) {
                sample(rgb, i);
                byte[] original = rgb.clone();
                long start = System.nanoTime();
                Decision d = controller.tick(rgb);
                latency[i] = System.nanoTime() - start;
                require(Arrays.equals(rgb, original), "input mutated");
                require(i != 0 || d.equals(IDLE), "non-neutral cold frame");
                require(Math.abs(d.pitchDelta()) <= 9 && Math.abs(d.yawDelta()) <= 14,
                        "invalid angle");
                require(!(d.forward() && d.back()) && !(d.left() && d.right()) &&
                    (!d.sprint() || d.forward() && !d.sneak()), "inconsistent decisions");
                if (run == 0) saved[i] = d;
                else require(d.equals(saved[i]), "model did not reset deterministically");
            }
        }
        for (byte[] bad : new byte[][]{null, new byte[1], new byte[rgb.length + 1]}) {
            try {
                controller.tick(bad);
                throw new AssertionError("bad frame accepted");
            } catch (IllegalArgumentException expected) {
                require(controller.tick(rgb).equals(IDLE), "bad-frame state retained");
            }
        }
        Arrays.sort(latency);
        System.out.printf(java.util.Locale.ROOT,
            "Controller 2 x 256 synthetic RGB frames matched. Warm p50 %.3f ms, p95 %.3f ms%n",
            latency[128] / 1e6, latency[243] / 1e6);
    }

    private static Trial armed() {
        var trial = new Trial();
        require(trial.arm(V, 0) == Status.READY, "valid trial rejected");
        return trial;
    }

    private static void decisions() {
        for (int bits = 0; bits < 128; bits++) {
            Trial trial = armed();
            for (int i = 1; i <= 8; i++) trial.commit(V, IDLE, TICK * i);
            Decision d = new Decision((bits & 1) != 0, (bits & 2) != 0, (bits & 4) != 0,
                (bits & 8) != 0, (bits & 16) != 0, (bits & 32) != 0, (bits & 64) != 0, 90, -90);
            Trial.Order result = trial.commit(V, d, TICK * 9);
            int expected = bits;
            if ((bits & 3) == 3) expected &= ~3;
            if ((bits & 12) == 12) expected &= ~12;
            if ((expected & 1) == 0 || (bits & 64) != 0) expected &= ~32;
            require(result.keys() == expected, "mixed direction " + bits);
            require(result.pitch() == 9 && result.yaw() == -14, "rotation bounds");
        }
        var trial = armed();
        var jump = new Decision(true, false, true, false, true, true, false, 0, 0);
        for (int i = 1; i <= 18; i++) {
            int mask = trial.commit(V, i == 11 ? IDLE : jump, i * TICK).keys();
            boolean yes = i == 9 || i == 10 || i == 18;
            require(((mask & Trial.JUMP) != 0) == yes, "jump-flight guard");
        }
        trial.clear();
        require(!trial.running(), "clear");
        View up = new View(SERVER, WORLD, PLAYER, Status.READY, true, 89, -22, 0, 0);
        trial.arm(up, 0);
        var turn = new Decision(false, false, false, false, false, false, false, 6f, 3.5f);
        Trial.Order command = trial.commit(up, turn, TICK);
        require(command.pitch() == 90 && command.yaw() == -18.5f, "pitch or yaw");
        require(trial.check(up, 2 * TICK) == Status.MANUAL, "camera override");
        try {
            armed().commit(V, new Decision(true,false,false,false,false,false,false,0,Float.NaN), TICK);
            throw new AssertionError("invalid angle");
        } catch (IllegalArgumentException expected) { /* rejected before applying any bit */ }
    }

    private static void time() {
        Trial trial = armed();
        require(!trial.due(1) && !trial.due(19_999_999L) && trial.due(TICK), "tick burst");
        require(trial.check(V, 400_000_000L) == Status.SLOW, "stall");
        require(trial.check(V, -1) == Status.SLOW, "clock moved backwards");
        require(trial.check(V, Trial.MAX_TIME) == Status.DONE, "wall clock limit");
        for (int i = 1; i <= 160; i++) trial.commit(V, IDLE, i * 30_000_000L);
        require(trial.check(V, 161 * 30_000_000L) == Status.DONE, "tick limit");
        trial.clear();
        require(trial.arm(V, Trial.MAX_TIME) == Status.READY, "explicit restart");
        var key = new Trial.Button();
        require(key.edge(true, true, false), "press");
        require(!key.edge(true, true, false), "repeat rearmed");
        require(key.edge(true, true, true), "second press ignored while running");
        require(!key.edge(false, false, false), "release");
        require(key.edge(false, true, true), "short cancel tap");
        require(!key.edge(false, true, false), "stale activation");
    }

    private static void train() {
        var model=Controller.load();
        var demo=new Controller.Lesson();
        var rgb=new byte[128*72*3];
        try {
            model.teach(demo,0);
            throw new AssertionError("no frame");
        } catch (IllegalStateException expected) { /* a new frame is required */ }
        try {
            demo.observe(new float[7],128);
            throw new AssertionError("invalid mask");
        } catch (IllegalArgumentException expected) { /* only seven actions */ }
        float[] invalid=new float[7];
        invalid[3]=Float.NaN;
        try {
            demo.observe(invalid,0);
            throw new AssertionError("invalid logit");
        } catch (IllegalArgumentException expected) { /* cannot poison a demo */ }
        for(int i=0;i<160;i++) {
            sample(rgb,i);
            model.tick(rgb);
            model.teach(demo,1);
            if (i==5) {
                try {
                    model.teach(demo,1);
                    throw new AssertionError("duplicate support frame");
                } catch (IllegalStateException expected) { /* exactly one label per image */ }
            }
            require(demo.ready()==(i==159),"timing");
        }
        model.reset();
        model.useLesson(demo);
        try {
            model.useLesson(demo);
            throw new AssertionError("double personalization");
        } catch (IllegalStateException expected) { /* one support sequence */ }
        demo.erase();
        require(model.adjustment(0)>0 && model.adjustment(1)<0 && !demo.ready(),"adaptation");
        for(int i=0;i<7;i++) require(Math.abs(model.adjustment(i))<=1.25f,"unbounded");
        require(model.tick(rgb).equals(IDLE),"cold playback");
        try {
            model.teach(demo,0);
            throw new AssertionError("self-labelled test data");
        } catch (IllegalStateException expected) { /* no updates during prediction */ }
        for(int i=0;i<24;i++) {
            sample(rgb,300+i);
            model.tick(rgb);
        }
        model.reset();
        for(int i=0;i<7;i++) require(model.adjustment(i)==0,"reset");
        // Compare the entire outgoing decision, not only the exposed offsets.
        var fresh=Controller.load();
        for(int i=0;i<160;i++) {
            sample(rgb,100+i);
            require(model.tick(rgb).equals(fresh.tick(rgb)), "residual demonstration state");
        }
    }

    public static void main(String[] args) {
        model();
        train();
        decisions();
        time();
        System.out.println("All 128 motion combinations, jump guard, camera and time limits passed");
    }
}
