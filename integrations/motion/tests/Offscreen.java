package dev.shiro.motion;

import java.nio.ByteBuffer;
import net.minecraft.class_1041;
import net.minecraft.class_276;
import net.minecraft.class_310;
import org.lwjgl.BufferUtils;
import org.lwjgl.egl.EGL;
import org.lwjgl.opengl.GL;
import static org.lwjgl.egl.EGL14.*;
import static org.lwjgl.opengl.GL30.*;

/** Linux/Mesa test only. No window, desktop or game. */
public final class Offscreen {
    static final class Client extends class_310 {
        final class_276 game;
        final class_1041 window;
        Client(int source, int texture, int width, int height) {
            game = new class_276() {
                @Override public int method_30277() { return texture; }
            };
            game.field_1476 = source;
            game.field_1480 = game.field_1482 = width;
            game.field_1477 = game.field_1481 = height;
            window = new class_1041() {
                @Override public int method_4489() { return width; }
                @Override public int method_4506() { return height; }
            };
        }
        @Override public class_1041 method_22683() { return window; }
        @Override public class_276 method_1522() { return game; }
    }

    private static final ShiroMotion.Local local = new ShiroMotion.Local();
    private static final Controller reference = Controller.load();

    private static void require(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }

    public static void main(String[] args) { exercise(() -> {}); }

    static void exercise(Runnable extra) {
        require("surfaceless".equals(System.getenv("EGL_PLATFORM")) &&
            System.getenv("DISPLAY") == null && System.getenv("WAYLAND_DISPLAY") == null,
            "A headless EGL environment is required");
        local.initialize();
        long display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
        int[] major = new int[1], minor = new int[1];
        require(display != EGL_NO_DISPLAY && eglInitialize(display, major, minor), "EGL display");
        long surface = EGL_NO_SURFACE, context = EGL_NO_CONTEXT;
        try {
            EGL.createDisplayCapabilities(display, major[0], minor[0]);
            require(eglBindAPI(EGL_OPENGL_API), "OpenGL API");
            var config = BufferUtils.createPointerBuffer(1);
            int[] count = new int[1];
            require(eglChooseConfig(display, new int[]{
                    EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                    EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_NONE
                }, config, count) && count[0] == 1, "Pbuffer configuration");
            context = eglCreateContext(display, config.get(0), EGL_NO_CONTEXT, new int[]{EGL_NONE});
            surface = eglCreatePbufferSurface(display, config.get(0),
                    new int[]{EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE});
            require(surface != EGL_NO_SURFACE && context != EGL_NO_CONTEXT &&
                    eglMakeCurrent(display, surface, surface, context), "EGL context");
            GL.createCapabilities();
            System.out.println("Headless GL " + glGetString(GL_VERSION) + ", " + glGetString(GL_RENDERER));
            var capture = new GamePixels();
            try {
                check(capture, 128, 72, false);
                check(capture, 256, 144, false);
                check(capture, 512, 288, true);
                check(capture, 640, 360, false);
                check(capture, 1920, 1080, false);
                check(capture, 1600, 1200, false);
                capture.dispose();
                check(capture, 512, 288, false);
            } finally {
                capture.dispose();
                local.clear();
            }
            extra.run();
            require(glGetError() == GL_NO_ERROR, "OpenGL error at disposal");
            System.out.println("Offscreen orientation, channels, scaling, isolation and GL restoration passed");
            System.out.println("Real GL-to-Controller decisions matched the CPU RGB reference");
        } finally {
            eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            if (context != EGL_NO_CONTEXT) eglDestroyContext(display, context);
            if (surface != EGL_NO_SURFACE) eglDestroySurface(display, surface);
            eglTerminate(display);
        }
    }

    private static void check(GamePixels capture, int width, int height, boolean checker) {
        // Top-left red, top-right yellow, bottom-left blue, bottom-right cyan.
        // A high-frequency green channel exercises both box-filter passes.
        ByteBuffer src = ByteBuffer.allocateDirect(width * height * 4);
        for (int y = 0; y < height; y++) for (int x = 0; x < width; x++) {
            int r = y >= height / 2 ? 255 : 0;
            int g = checker ? ((x ^ y) & 1) * 254 : x >= width / 2 ? 255 : 0;
            src.put((byte) r).put((byte) g).put((byte)(255 - r)).put((byte) 17);
        }
        int texture = glGenTextures(), source = glGenFramebuffers();
        int read = glGenFramebuffers(), draw = glGenFramebuffers();
        int render = glGenRenderbuffers(), pack = glGenBuffers();
        try {
            glBindTexture(GL_TEXTURE_2D, texture);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0,
                GL_RGBA, GL_UNSIGNED_BYTE, src.flip());
            glBindFramebuffer(GL_FRAMEBUFFER, source);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
            require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE, "source");
            glBindFramebuffer(GL_READ_FRAMEBUFFER, read);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, draw);
            glBindRenderbuffer(GL_RENDERBUFFER, render);
            glBindBuffer(GL_PIXEL_PACK_BUFFER, pack);
            glPixelStorei(GL_PACK_ALIGNMENT, 8);
            glPixelStorei(GL_PACK_ROW_LENGTH, 200);
            glPixelStorei(GL_PACK_SKIP_ROWS, 4);
            glPixelStorei(GL_PACK_SKIP_PIXELS, 5);
            glEnable(GL_SCISSOR_TEST);
            glScissor(0, 0, 1, 1);
            glEnable(GL_FRAMEBUFFER_SRGB);
            for (int bad = 0; bad < 2; bad++) {
                try {
                    capture.read(bad == 0 ? 0 : source, texture + 1, width, height);
                    throw new AssertionError("Accepted default or foreign buffer");
                } catch (IllegalStateException expected) {
                    restored(read, draw, render, pack);
                }
            }

            byte[] frame = capture.read(source, texture, width, height);
            restored(read, draw, render, pack);
            require(frame.length == 128 * 72 * 3, "incorrect byte count");
            int i = 0;
            byte[] expected = new byte[frame.length];
            for (int y = 0; y < 72; y++) for (int x = 0; x < 128; x++) {
                int r = y < 36 ? 255 : 0;
                int g = checker ? 127 : x < 64 ? 0 : 255;
                expected[i++] = (byte)r;
                expected[i++] = (byte)g;
                expected[i++] = (byte)(255 - r);
            }
            require(java.util.Arrays.equals(frame, expected), "incorrect top-down RGB or reduction");
            capture.erase();
            for (byte value : frame) require(value == 0, "CPU copy retained");
            var client = new Client(source, texture, width, height);
            require(reference.tick(expected).equals(local.next(client)), "GL inference mismatch");
            restored(read, draw, render, pack);
            if (width == 1920) {
                checkArea(capture, source, texture);
                restored(read, draw, render, pack);
            }
            if (width == 640) {
                client.game.field_1480--;
                require(local.next(client) == null, "unstable viewport");
                client.game.field_1480++;
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA,
                    GL_UNSIGNED_BYTE, ByteBuffer.allocateDirect(width * height * 4));
                require(local.next(client) == null, "empty frame");
                local.clear();
                reference.reset();
                restored(read, draw, render, pack);
            }
        } finally {
            glDeleteBuffers(pack);
            glDeleteRenderbuffers(render);
            glDeleteFramebuffers(read);
            glDeleteFramebuffers(draw);
            glDeleteFramebuffers(source);
            glDeleteTextures(texture);
        }
    }

    private static void checkArea(GamePixels capture, int source, int texture) {
        // A deterministic high-frequency signal. Each target pixel corresponds
        // to exactly 15 x 15 source pixels, so a CPU box average is unambiguous.
        int[] sum = new int[128 * 72];
        ByteBuffer noise = ByteBuffer.allocateDirect(1920 * 1080 * 4);
        var random = new java.util.SplittableRandom(71223L);
        for (int y = 0; y < 1080; y++) for (int x = 0; x < 1920; x++) {
            byte value = (byte) random.nextInt(256);
            noise.put(value).put(value).put(value).put((byte)255);
            sum[(71 - y / 15) * 128 + x / 15] += value & 255;
        }
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1920, 1080, 0, GL_RGBA,
            GL_UNSIGNED_BYTE, noise.flip());
        byte[] image = capture.read(source, texture, 1920, 1080);
        double squared = 0;
        for (int i = 0; i < sum.length; i++) {
            double difference = (image[3 * i] & 255) - sum[i] / 225.0;
            squared += difference * difference;
        }
        capture.erase();
        double rms = Math.sqrt(squared / sum.length);
        System.out.printf(java.util.Locale.ROOT,
            "Full HD white noise vs area filter, RMS %.3f of 255%n", rms);
        require(rms < 5, "Full HD reduction lost high-frequency samples");
    }

    private static void restored(int read, int draw, int render, int pack) {
        require(glGetError() == GL_NO_ERROR, "OpenGL error");
        require(glGetInteger(GL_READ_FRAMEBUFFER_BINDING) == read &&
                glGetInteger(GL_DRAW_FRAMEBUFFER_BINDING) == draw &&
                glGetInteger(GL_RENDERBUFFER_BINDING) == render &&
                glGetInteger(GL_PIXEL_PACK_BUFFER_BINDING) == pack &&
                glGetInteger(GL_PACK_ALIGNMENT) == 8 &&
                glGetInteger(GL_PACK_ROW_LENGTH) == 200 &&
                glGetInteger(GL_PACK_SKIP_ROWS) == 4 &&
                glGetInteger(GL_PACK_SKIP_PIXELS) == 5 &&
                glIsEnabled(GL_FRAMEBUFFER_SRGB) && glIsEnabled(GL_SCISSOR_TEST),
                "GL state leaked");
    }
}
