package dev.shiro.motion;

import java.io.*;
import java.lang.management.ManagementFactory;
import java.nio.ByteBuffer;
import java.util.Random;
import static org.lwjgl.opengl.GL30.*;

/**
 * Actual packaged input path against owned offscreen GL color textures.
 * Delayed ticks use a deterministic injected clock. Timing uses nanoTime.
 */
public final class PackedFrame {
    private static final long MS = 1_000_000L, STEP = 50 * MS;
    private static final int STEPS = 160;
    private static final com.sun.management.ThreadMXBean CPU =
            (com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean();

    private static void require(boolean test, String reason) {
        if (!test) throw new AssertionError(reason);
    }

    // No physical input generated. The scene supplies a Game, Key and Player double.
    private static void delays() {
        for (int mode = 0; mode < 6; mode++) {
            try (var g = new DriftPixels.Scene()) {
                g.pattern(5);
                g.options.demo.push();
                g.begin(STEP);
                g.options.demo.down = false;
                g.release();
                require(g.worker.watching(), "start demonstration");
                int n = mode == 0 ? 12 : Controller.Lesson.FRAMES;
                for (int i = 0; i < n; i++) {
                    g.options.move[0].down = i >= 4;
                    g.options.move[5].down = i >= 24;
                    g.options.move[4].down = i % 11 < 3;
                    int down = g.options.down();
                    g.begin(STEP);
                    require(!g.worker.active() && g.options.down() == down && g.player.turns == 0,
                            "changed demonstration");
                    g.worker.end(g, g.toggle);
                    require(g.options.down() == down, "modified physical input at tick end");
                }
                for (var k : g.options.move) {
                    require(k.sets == 0 && k.unsets == 0, "emitted a key while learning");
                    k.down = false;
                }
                if (mode == 0) {
                    g.afterRead = () -> g.now += 301 * MS;
                    g.begin(STEP);
                    g.release();
                } else if (mode == 1) {
                    require(g.worker.learned(), "ready to forget");
                    g.begin(60_000 * MS);
                    g.release();
                } else {
                    require(g.worker.learned(), "ready for trial");
                    g.automatic();
                    require(!g.worker.learned(), "pending demonstration");
                    for (int i = 0; i < 5; i++) {
                        g.pattern(8 + i);
                        g.begin(STEP);
                        g.release();
                    }
                    int turns = g.player.turns;
                    int[] reads = {0};
                    g.afterRead = () -> reads[0]++;
                    switch (mode) {
                        case 2 -> {
                            g.pattern(19);
                            g.begin(351 * MS);
                            require(reads[0] == 0, "captured after pre-check deadline");
                        }
                        case 3 -> {
                            g.pattern(19);
                            g.afterRead = () -> { reads[0]++; g.now += 301 * MS; };
                            g.begin(STEP);
                            require(reads[0] == 1, "missing late result");
                        }
                        case 4 -> g.begin(200 * MS);
                        case 5 -> {
                            for (int k = 1; k <= 3; k++) {
                                g.begin(25 * MS);
                                require(g.worker.active() && g.options.down() == 0
                                        && g.player.turns == turns, "duplicate response");
                                g.release();
                            }
                            g.begin(25 * MS);
                        }
                    }
                    require(g.options.down() == 0 && g.player.turns == turns, "late actuation");
                    g.release();
                }
                g.stopCheck();
                require(!g.worker.learned(), "stale demonstration");
                g.afterRead = () -> {};
                g.pattern(41);
                g.begin(STEP);
                g.release();
                g.stopCheck();
            }
        }
    }

    private static long fold(long checksum, Controller.Decision x) {
        int keys = (x.forward() ? 1 : 0) | (x.back() ? 2 : 0) | (x.left() ? 4 : 0)
                | (x.right() ? 8 : 0) | (x.jump() ? 16 : 0)
                | (x.sprint() ? 32 : 0) | (x.sneak() ? 64 : 0);
        checksum = checksum * 131 + keys;
        checksum = checksum * 131 + Float.floatToRawIntBits(x.pitchDelta());
        return checksum * 131 + Float.floatToRawIntBits(x.yawDelta());
    }

    private static final class View implements AutoCloseable {
        final int texture = glGenTextures(), source = glGenFramebuffers();
        final int w, h;
        final Offscreen.Client client;
        long now;
        final DriftMotion.Capture capture = new DriftMotion.Capture(() -> now);
        final GamePixels raw = new GamePixels();
        final Controller model = Controller.load();
        final Drift correction = Drift.load();

        View(int width, int height) {
            w = width;
            h = height;
            var seed = new Random(1734200);
            var data = ByteBuffer.allocateDirect(w * h * 4);
            for (int i = 0; i < w * h; i++) data.putInt(seed.nextInt());
            glBindTexture(GL_TEXTURE_2D, texture);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data.flip());
            glBindFramebuffer(GL_FRAMEBUFFER, source);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
            require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE, "invalid texture");
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            client = new Offscreen.Client(source, texture, w, h);
            capture.initialize();
        }

        void update(int index) {
            glBindFramebuffer(GL_FRAMEBUFFER, source);
            glEnable(GL_SCISSOR_TEST);
            int x = (index * 7) % 110, y = (index * 3) % 54;
            glScissor(x * w / 128, y * h / 72, w / 8, h / 5);
            glClearColor(.2f + (index % 3) * .33f, .15f, (index % 5) * .2f, 1f);
            glClear(GL_COLOR_BUFFER_BIT);
            glDisable(GL_SCISSOR_TEST);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glFinish();
            now += STEP;
        }

        void sample(DataOutputStream out, int count) throws IOException {
            long hash = 0;
            long[][] times = new long[5][count];
            for (int i = -STEPS; i < count; i++) {
                if (i % STEPS == 0) {
                    capture.clear();
                    model.reset();
                    correction.clear();
                }
                update(i + STEPS);
                // Two passes on the same rendered frame. Alternate order at
                // each tick to avoid giving one path every first read.
                Controller.Decision a = null, b = null;
                for (int j = 0; j < 2; j++) {
                    if (((i + j) & 1) != 0) {
                        long cpu = CPU.getCurrentThreadCpuTime();
                        long start = System.nanoTime();
                        a = capture.next(client);
                        long end = System.nanoTime();
                        long cost = CPU.getCurrentThreadCpuTime() - cpu;
                        if (i >= 0) {
                            times[0][i] = end - start;
                            times[1][i] = cost;
                        }
                    } else {
                        long start = System.nanoTime();
                        byte[] rgb = raw.read(source, texture, w, h);
                        long mid = System.nanoTime();
                        b = correction.fresh(model, model.tick(rgb));
                        long at = System.nanoTime();
                        raw.erase();
                        long end = System.nanoTime();
                        if (i >= 0) {
                            times[2][i] = mid - start;
                            times[3][i] = at - mid;
                            times[4][i] = end - at;
                        }
                    }
                }
                require(a != null && a.equals(b), "raw and guarded mismatch");
                require(glGetError() == GL_NO_ERROR, "GL fault");
                hash = fold(hash, a);
            }
            out.writeInt(w);
            out.writeInt(h);
            out.writeInt(count);
            out.writeLong(hash);
            for (long[] column : times) for (long value : column) out.writeLong(value);
        }

        @Override public void close() {
            capture.clear();
            require(capture.cleared(), "retained GL history");
            raw.dispose();
            glDeleteFramebuffers(source);
            glDeleteTextures(texture);
        }
    }

    public static void main(String[] args) {
        Offscreen.exercise(() -> {
            delays();
            try (var out = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(args[0])))) {
                for (int w : new int[]{128, 1280, 1920}) {
                    try (var v = new View(w, w * 9 / 16)) {
                        v.sample(out, 2 * STEPS);
                    }
                }
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            System.out.println("Six late or stopped lessons passed. Resolution timings complete.");
        });
    }
}
