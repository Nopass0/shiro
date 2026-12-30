package dev.shiro.motion;

import java.io.IOException;
import java.util.Arrays;

/**
 * Standalone evaluation path only. It has neither Fabric callbacks nor key access.
 * Every tick needs valid game pixels and the caller's current permission.
 */
final class MotionLease {
    static final long MS = 1_000_000L;
    static final long LIMIT = 75 * MS, LOSS = 200 * MS, MAX_GAP = 350 * MS;
    static final Controller.Decision IDLE = new Controller.Decision(
        false, false, false, false, false, false, false, 0, 0);
    private final Controller model = Controller.load();
    private final Cadence.Expiry head;
    private final byte[] previous = new byte[Cadence.PIXELS];
    private Controller.Decision command = IDLE;
    private boolean armed;
    private int duplicate = -1;
    private long last, observed;

    MotionLease(String path) throws IOException {
        head = new Cadence.Expiry(path);
    }

    void arm() {
        if (armed) throw new IllegalStateException("explicit cancellation required");
        armed = true;
    }

    int age() { return duplicate; }
    Controller.Decision source() { return command; }

    Controller.Decision cancel() {
        armed = false;
        duplicate = -1;
        last = observed = 0;
        command = IDLE;
        model.reset();
        Arrays.fill(previous, (byte) 0);
        Arrays.fill(head.input, 0);
        Arrays.fill(head.hidden, 0);
        Arrays.fill(head.future, 0);
        return null;
    }

    boolean cleared() {
        if (armed || duplicate != -1 || command != IDLE || last != 0 || observed != 0) return false;
        for (byte b: previous) if (b != 0) return false;
        for (float[] a: new float[][] {head.input, head.hidden, head.future})
            for (float z: a) if (z != 0) return false;
        return true;
    }

    private static boolean valid(byte[] rgb) {
        if (rgb == null || rgb.length != Cadence.PIXELS) return false;
        for (int i=3; i<rgb.length; i+=3)
            if (rgb[i]!=rgb[0] || rgb[i+1]!=rgb[1] || rgb[i+2]!=rgb[2]) return true;
        return false;
    }

    static Controller.Decision restrict(Controller.Decision d, int mask) {
        boolean forward = d.forward() && (mask & 1) != 0;
        return new Controller.Decision(
            forward, d.back() && (mask & 2) != 0, d.left() && (mask & 4) != 0,
            d.right() && (mask & 8) != 0, d.jump() && (mask & 16) != 0,
            forward && d.sprint() && (mask & 32) != 0,
            d.sneak() && (mask & 64) != 0, 0, 0);
    }

    /**
     * accepted is the previous applied key mask. Invalid capture or a failed external
     * guard cancels immediately. Cancellation persists until an explicit new arm.
     */
    Controller.Decision next(boolean permitted, byte[] rgb, long now, int accepted) {
        if (!armed) return null;
        if (!permitted || (accepted & ~127) != 0 || !valid(rgb)) return cancel();
        if (duplicate >= 0 && (now-last < 0 || now-last > MAX_GAP)) return cancel();
        last = now;
        if (duplicate >= 0 && Arrays.equals(previous, rgb)) {
            duplicate++;
            long gap = now - observed;
            if (duplicate > 3 || gap < 0 || gap >= LOSS) return cancel();
            if (duplicate > 1 || gap > LIMIT) return IDLE;
            var held = Cadence.expire(command, 1, head.future, .60f, .35f, .40f);
            return restrict(held, accepted);
        }
        duplicate = 0;
        observed = now;
        System.arraycopy(rgb, 0, previous, 0, previous.length);
        command = model.tick(rgb);
        head.predict(model);
        return command;
    }
}
