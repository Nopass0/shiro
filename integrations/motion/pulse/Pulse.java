package dev.shiro.motion;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.util.Arrays;

/**
 * Correct W and jump only when the original, fresh proposal is already
 * moving and the screen refreshed less than 7/8 of the last eight ticks.
 * No game state, clock, raw RGB, or player labels enter the correction.
 */
final class Pulse {
    private static final int F = 43, IN = 3 * F + 2, H = 32, OUT = 12;
    private final float[] mean, inv, a, ab, b, bb, costs;
    private final float[] history = new float[IN], x = new float[IN];
    private final float[] h = new float[H], p = new float[OUT];
    private int fresh, span, delay;

    static Pulse load() {
        try (var stream = Pulse.class.getResourceAsStream("/shiro/pulse.bin")) {
            if (stream == null) throw new IllegalStateException("Pulse weights missing");
            return new Pulse(new DataInputStream(new BufferedInputStream(stream)));
        } catch (IOException failure) {
            throw new IllegalStateException("Invalid Pulse weights", failure);
        }
    }

    Pulse(DataInputStream in) throws IOException {
        if (in.readInt() != 0x53485031) throw new IOException("Pulse version");
        mean = read(in, IN);
        inv = read(in, IN);
        a = read(in, H * IN);
        ab = read(in, H);
        b = read(in, OUT * H);
        bb = read(in, OUT);
        costs = read(in, 8);
        for (float v : inv) if (v <= 0 || v > 10.01f) throw new IOException("scale");
        for (float v : costs) if (v < 0 || v > 4) throw new IOException("cost");
        if (in.read() >= 0) throw new IOException("trailing data");
    }

    private static float[] read(DataInputStream in, int count) throws IOException {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) {
            float v = in.readFloat();
            if (!Float.isFinite(v) || Math.abs(v) > 256) throw new IOException("weight");
            values[i] = v;
        }
        return values;
    }

    private void record(int observed) {
        fresh = ((fresh << 1) | observed) & 255;
        span = Math.min(8, span + 1);
    }

    void repeat() {
        if (delay < 1 || delay >= 4) throw new IllegalStateException("unexpected repeated image");
        record(0);
        delay++;
    }

    Controller.Decision fresh(Controller model, Controller.Decision d) {
        if (delay != 0) {
            System.arraycopy(history, 0, history, F, F);
            for (int i = 0; i < F; i++)
                history[2 * F + i] = .25f * history[i] + .75f * history[2 * F + i];
        }
        float[] motor = model.scores(), plan = model.forecast(), visual = model.features();
        System.arraycopy(motor, 0, history, 0, 7);
        System.arraycopy(motor, 24, history, 7, 15);
        System.arraycopy(plan, 0, history, 22, 7);
        System.arraycopy(plan, 9, history, 29, 2);
        System.arraycopy(visual, 240, history, 31, 4);
        history[35] = d.forward() ? 1 : 0;
        history[36] = d.back() ? 1 : 0;
        history[37] = d.left() ? 1 : 0;
        history[38] = d.right() ? 1 : 0;
        history[39] = d.jump() ? 1 : 0;
        history[40] = d.sprint() ? 1 : 0;
        history[41] = d.sneak() ? 1 : 0;
        boolean turns = Math.abs(d.yawDelta()) >= .75f;
        history[42] = turns ? Math.signum(d.yawDelta()) : 0;
        record(1);
        history[3 * F] = delay;
        history[3 * F + 1] = (float) Integer.bitCount(fresh) / span;
        delay = 1;
        if (history[3 * F] == 0 || history[3 * F + 1] >= .875f
                || !(d.forward() || d.jump() || turns)) return d;

        for (int j = 0; j < IN; j++)
            x[j] = Math.max(-6f, Math.min(6f, (history[j] - mean[j]) * inv[j]));
        for (int i = 0; i < H; i++) {
            float v = ab[i];
            for (int j = 0; j < IN; j++) v += x[j] * a[i * IN + j];
            h[i] = (float) Math.tanh(v);
        }
        for (int i = 0; i < OUT; i++) {
            float v = bb[i];
            for (int j = 0; j < H; j++) v += h[j] * b[i * H + j];
            p[i] = 1f / (1f + (float) Math.exp(-v));
        }
        boolean keep = prefer(0, 8, 0, turns);
        boolean walk = d.forward() ? d.jump() || keep : turns && !d.back() && keep;
        boolean leap = (d.jump() || (turns && walk)) && prefer(4, 9, 4, turns);
        if (walk == d.forward() && leap == d.jump()) return d;
        return new Controller.Decision(walk, d.back(), d.left(), d.right(), leap,
                walk && d.sprint(), d.sneak(), d.pitchDelta(), d.yawDelta());
    }

    private boolean prefer(int key, int joint, int offset, boolean turns) {
        float v = p[key] - costs[offset];
        if (turns) v += .65f * (p[joint] - costs[offset + 1]);
        v -= costs[offset + 2] * (1f - p[11]);
        v += costs[offset + 3] * (history[35 + key] - .5f);
        return v >= 0;
    }

    void clear() {
        fresh = span = delay = 0;
        Arrays.fill(history, 0);
        Arrays.fill(x, 0);
        Arrays.fill(h, 0);
        Arrays.fill(p, 0);
    }

    boolean cleared() {
        if (fresh != 0 || span != 0 || delay != 0) return false;
        for (float[] values : new float[][] {history, x, h, p})
            for (float value : values) if (value != 0) return false;
        return true;
    }
}
