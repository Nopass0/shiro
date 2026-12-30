package dev.shiro.motion;

import java.io.*;
import java.lang.management.ManagementFactory;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.util.*;

/**
 * Compare Java kernels in separate processes without Minecraft, assets or an
 * attached display. No timers in the full bitwise parity path.
 */
public final class PackedProbe {
    private static final int W = 128, H = 72, N = W * H * 3, LENGTH = 160;
    private static final int[] SCENES = {2, 1, 0, 3, 4, 2};
    private final Controller model = Controller.load();
    private final Drift drift = Drift.load();
    private final byte[][][] cases = new byte[5][96][N];

    private PackedProbe() {
        var r = new Random(977310);
        byte[] texture = new byte[256 * 128 * 3];
        r.nextBytes(texture);
        for (int kind = 0; kind < cases.length; kind++) {
            for (int t = 0; t < cases[kind].length; t++) {
                byte[] rgb = cases[kind][t];
                int dx = kind == 1 ? 0 : kind == 2 ? t : t * 4;
                int dy = kind == 1 ? 0 : t;
                if (kind == 0) {
                    r.nextBytes(rgb);
                    continue;
                }
                for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                    int to = 3 * (W * y + x);
                    int from = 3 * (256 * (((dy + y) >> 2) & 127) + (((x + dx) >> 2) & 255));
                    for (int c = 0; c < 3; c++) {
                        rgb[to + c] = kind == 4 ? (byte) (((x + y + t + c) % 8) * 8)
                                : (byte) (texture[from + c] + t % 6 + 128);
                    }
                }
            }
        }
    }

    private void reset() {
        model.reset();
        drift.clear();
    }

    private static int keys(Controller.Decision a) {
        return (a.forward() ? 1 : 0) | (a.back() ? 2 : 0) | (a.left() ? 4 : 0)
                | (a.right() ? 8 : 0) | (a.jump() ? 16 : 0) | (a.sprint() ? 32 : 0)
                | (a.sneak() ? 64 : 0);
    }

    private static long fold(long value, Controller.Decision d) {
        value = value * 2311 + keys(d);
        value = value * 2311 + Float.floatToRawIntBits(d.pitchDelta());
        return value * 2311 + Float.floatToRawIntBits(d.yawDelta());
    }

    private static void write(DataOutputStream data, Controller.Decision d) throws IOException {
        data.writeByte(keys(d));
        data.writeInt(Float.floatToRawIntBits(d.pitchDelta()));
        data.writeInt(Float.floatToRawIntBits(d.yawDelta()));
    }

    private static void write(DataOutputStream data, float[] values) throws IOException {
        for (float v : values) {
            if (!Float.isFinite(v)) throw new AssertionError("invalid float");
            data.writeInt(Float.floatToRawIntBits(v));
        }
    }

    private void compare(DataOutputStream data, byte[] rgb, Controller.Lesson demo, int mask)
            throws IOException {
        var decision = model.tick(rgb);
        write(data, decision);
        if (demo == null) write(data, drift.fresh(model, decision));
        else model.teach(demo, mask);
        write(data, model.features());
        write(data, model.scores());
        write(data, model.forecast());
    }

    private void synthetic(DataOutputStream data) throws IOException {
        var random = new Random(881173);
        for (int i = 0; i < cases.length; i++) {
            var lesson = new Controller.Lesson();
            reset();
            for (int t = 0; t < LENGTH; t++) {
                int mask = random.nextInt(128);
                compare(data, cases[i][t % 96], lesson, mask);
            }
            for (int mode = 0; mode < 3; mode++) {
                reset();
                if (mode > 0) model.useLesson(lesson);
                for (int t = 0; t < LENGTH; t++) {
                    if (mode == 2 && t > 0)
                        for (int k = 0; k < t % 4; k++) drift.repeat();
                    compare(data, cases[(i + 1) % cases.length][t % 96], null, 0);
                }
            }
            lesson.erase();
        }
        reset();
    }

    private void verify(int count) throws Exception {
        var digest = MessageDigest.getInstance("SHA-256");
        try (var data = new DataOutputStream(new BufferedOutputStream(
                new DigestOutputStream(OutputStream.nullOutputStream(), digest)))) {
            if (count == 0) {
                synthetic(data);
                count = LENGTH * cases.length * 4;
            } else {
                var input = new DataInputStream(new BufferedInputStream(System.in));
                byte[] rgb = new byte[N];
                for (int i = 0; i < count; i++) {
                    if (i % LENGTH == 0) reset();
                    input.readFully(rgb);
                    compare(data, rgb, null, 0);
                }
                if (input.read() != -1) throw new IOException("extra images");
            }
        }
        System.out.println("CHECK " + count + " " + HexFormat.of().formatHex(digest.digest()));
    }

    private long loop(long[] samples) {
        long sum = 0;
        byte[][] scene = cases[0];
        for (int t = 0; t < samples.length; t++) {
            if (t % LENGTH == 0) {
                reset();
                scene = cases[SCENES[t / LENGTH % SCENES.length]];
            }
            var rgb = scene[t % 96];
            long start = System.nanoTime();
            var d = drift.fresh(model, model.tick(rgb));
            samples[t] = System.nanoTime() - start;
            sum = fold(sum, d);
        }
        return sum;
    }

    private void measure(int rounds) throws IOException {
        var bean = (com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean();
        if (!bean.isCurrentThreadCpuTimeSupported() || !bean.isThreadAllocatedMemorySupported())
            throw new IllegalStateException("CPU or allocation counter unavailable");
        if (!bean.isThreadCpuTimeEnabled()) bean.setThreadCpuTimeEnabled(true);
        if (!bean.isThreadAllocatedMemoryEnabled()) bean.setThreadAllocatedMemoryEnabled(true);
        int cycle = LENGTH * SCENES.length;
        long warm = loop(new long[3 * cycle]);
        long[] samples = new long[rounds * cycle];
        long a = bean.getCurrentThreadAllocatedBytes();
        long cpu = bean.getCurrentThreadCpuTime(), start = System.nanoTime();
        long sum = loop(samples);
        long wall = System.nanoTime() - start;
        cpu = bean.getCurrentThreadCpuTime() - cpu;
        a = bean.getCurrentThreadAllocatedBytes() - a;
        var data = new DataOutputStream(new BufferedOutputStream(System.out));
        data.writeLong(warm);
        data.writeLong(sum);
        data.writeLong(wall);
        data.writeLong(cpu);
        data.writeLong(a);
        for (long elapsed : samples) data.writeLong(elapsed);
        data.flush();
    }

    public static void main(String[] args) throws Exception {
        int n = Integer.parseInt(args[1]);
        if (n < 0 || n > 40000) throw new IllegalArgumentException();
        var test = new PackedProbe();
        if (args[0].equals("verify")) test.verify(n);
        else if (args[0].equals("time") && n > 0 && n <= 20) test.measure(n);
        else throw new IllegalArgumentException();
    }
}
