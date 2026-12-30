package dev.shiro.motion;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.util.Arrays;

/**
 * Optional veto only. Receives the same visual history as Pulse plus its current
 * scores. No access to motion APIs, world geometry, labels, or support flags.
 * trialStart -> one call to record per submitted tick -> clear on disarm.
 */
final class Impulse {
    static final int IN = 145, H = 24, OUT = 6;
    private final float[] mean, scale, a, ab, b, bb, cost;
    private final float[] x = new float[IN], h = new float[H];
    private int ticks;

    static Impulse load() {
        try (var s = Impulse.class.getResourceAsStream("/shiro/impulse.bin")) {
            if (s == null) throw new IllegalStateException("Impulse weights missing");
            return new Impulse(new DataInputStream(new BufferedInputStream(s)));
        } catch (IOException e) {
            throw new IllegalStateException("Invalid Impulse weights", e);
        }
    }

    private static float[] read(DataInputStream in, int length) throws IOException {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            float v = in.readFloat();
            if (!Float.isFinite(v) || Math.abs(v) > 256) throw new IOException("weight");
            values[i] = v;
        }
        return values;
    }

    Impulse(DataInputStream in) throws IOException {
        if (in.readInt() != 0x53484931) throw new IOException("Impulse version");
        mean = read(in, IN);
        scale = read(in, IN);
        a = read(in, H * IN);
        ab = read(in, H);
        b = read(in, OUT * H);
        bb = read(in, OUT);
        cost = read(in, 4);
        for (float v : scale) if (!(v > 0 && v <= 10.01f)) throw new IOException("scale");
        for (float v : cost) if (v < 0 || v > 1) throw new IOException("cost");
        if (in.read() != -1) throw new IOException("trailing");
    }

    void record() {
        ticks++;
    }

    private float probability(int output) {
        float value = bb[output];
        for (int i = 0; i < H; i++) value += h[i] * b[output * H + i];
        return 1f / (1f + (float)Math.exp(-value));
    }

    // Called only for an existing positive jump proposal during sparse updates.
    boolean keep(float[] history, float[] pulse, boolean forward) {
        // Trial.commit additionally blocks all first eight jump starts.
        if (ticks < 9) return true;
        if (history.length != 131 || pulse.length != 12 || history[130] >= .875f)
            throw new IllegalStateException("Unexpected frame");
        System.arraycopy(history, 0, x, 0, 131);
        System.arraycopy(pulse, 0, x, 131, 12);
        x[143] = forward ? 1 : 0;
        x[144] = 1;
        for (int i = 0; i < IN; i++)
            x[i] = Math.max(-6f, Math.min(6f, (x[i] - mean[i]) * scale[i]));
        for (int i = 0; i < H; i++) {
            float v = ab[i];
            for (int j = 0; j < IN; j++) v += a[i * IN + j] * x[j];
            h[i] = (float)Math.tanh(v);
        }
        float priority = probability(4) + cost[0] * probability(1) - cost[1] * probability(3);
        float threshold = cost[2] * (history[130] <= .36f ? 1 - cost[3] : 1);
        return priority >= threshold;
    }

    void clear() {
        ticks = 0;
        Arrays.fill(x, 0);
        Arrays.fill(h, 0);
    }

    boolean cleared() {
        if (ticks != 0) return false;
        for (float v : x) if (v != 0) return false;
        for (float v : h) if (v != 0) return false;
        return true;
    }
}
