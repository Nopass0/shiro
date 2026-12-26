package dev.shiro.motion;

import java.nio.ByteBuffer;
import java.util.Arrays;
import org.lwjgl.opengl.GL;
import static org.lwjgl.opengl.GL30.*;

/**
 * Synchronous capture on the client's GL thread. The input must be the
 * game's own offscreen color texture, never framebuffer zero or a window.
 */
final class GamePixels {
    private static final int W = Controller.WIDTH, H = Controller.HEIGHT;
    private static final int SIZE = W * H * 3;
    private final byte[] rgb = new byte[SIZE];
    private final ByteBuffer pixels = ByteBuffer.allocateDirect(SIZE);
    private final int[] frame = new int[4], color = new int[4];

    byte[] read(int source, int texture, int width, int height) {
        if (source <= 0 || texture <= 0 || width < W || height < H ||
                !GL.getCapabilities().OpenGL30 || !glIsFramebuffer(source))
            throw new IllegalStateException("Missing game color framebuffer");
        int read = glGetInteger(GL_READ_FRAMEBUFFER_BINDING);
        int draw = glGetInteger(GL_DRAW_FRAMEBUFFER_BINDING);
        int render = glGetInteger(GL_RENDERBUFFER_BINDING);
        int pack = glGetInteger(GL_PIXEL_PACK_BUFFER_BINDING);
        int align = glGetInteger(GL_PACK_ALIGNMENT);
        int stride = glGetInteger(GL_PACK_ROW_LENGTH);
        int rows = glGetInteger(GL_PACK_SKIP_ROWS), columns = glGetInteger(GL_PACK_SKIP_PIXELS);
        boolean scissor = glIsEnabled(GL_SCISSOR_TEST);
        boolean srgb = glIsEnabled(GL_FRAMEBUFFER_SRGB);
        try {
            glBindFramebuffer(GL_FRAMEBUFFER, source);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE ||
                    glGetInteger(GL_READ_BUFFER) != GL_COLOR_ATTACHMENT0 ||
                    glGetInteger(GL_SAMPLES) != 0 ||
                    attachment(GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE) != GL_TEXTURE ||
                    attachment(GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME) != texture)
                throw new IllegalStateException("Unsupported game color framebuffer");

            if (scissor) glDisable(GL_SCISSOR_TEST);
            if (srgb) glDisable(GL_FRAMEBUFFER_SRGB);
            // Successive exact 2x box reductions after the first bilinear pass
            // avoid sparsely sampling a large scene. Flip Y only on the last
            // transfer, so glReadPixels outputs tightly packed top-down RGB.
            int level = 0;
            while (level + 1 < frame.length && width >= (W << (level + 1)) &&
                    height >= (H << (level + 1))) level++;
            for (; level >= 0; level--) {
                int w = W << level, h = H << level;
                target(level, w, h);
                glBlitFramebuffer(0, 0, width, height, 0, level == 0 ? h : 0,
                    w, level == 0 ? 0 : h, GL_COLOR_BUFFER_BIT, GL_LINEAR);
                glBindFramebuffer(GL_READ_FRAMEBUFFER, frame[level]);
                width = w;
                height = h;
            }
            glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
            glPixelStorei(GL_PACK_ROW_LENGTH, 0);
            glPixelStorei(GL_PACK_SKIP_ROWS, 0);
            glPixelStorei(GL_PACK_SKIP_PIXELS, 0);
            pixels.clear();
            glReadPixels(0, 0, W, H, GL_RGB, GL_UNSIGNED_BYTE, pixels);
            pixels.get(rgb);
            return rgb;
        } finally {
            glPixelStorei(GL_PACK_SKIP_PIXELS, columns);
            glPixelStorei(GL_PACK_SKIP_ROWS, rows);
            glPixelStorei(GL_PACK_ROW_LENGTH, stride);
            glPixelStorei(GL_PACK_ALIGNMENT, align);
            glBindBuffer(GL_PIXEL_PACK_BUFFER, pack);
            glBindRenderbuffer(GL_RENDERBUFFER, render);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, read);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, draw);
            if (srgb) glEnable(GL_FRAMEBUFFER_SRGB);
            if (scissor) glEnable(GL_SCISSOR_TEST);
        }
    }

    private static int attachment(int field) {
        return glGetFramebufferAttachmentParameteri(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, field);
    }

    private void target(int level, int w, int h) {
        if (frame[level] == 0) {
            frame[level] = glGenFramebuffers();
            color[level] = glGenRenderbuffers();
            if (frame[level] == 0 || color[level] == 0)
                throw new IllegalStateException("Cannot allocate RGB buffer");
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, frame[level]);
            glBindRenderbuffer(GL_RENDERBUFFER, color[level]);
            glRenderbufferStorage(GL_RENDERBUFFER, GL_RGB8, w, h);
            glFramebufferRenderbuffer(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                    GL_RENDERBUFFER, color[level]);
            if (glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
                throw new IllegalStateException("Incomplete RGB buffer");
        } else {
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, frame[level]);
        }
    }

    // Clear the only CPU copies after inference, including failure paths.
    void erase() {
        Arrays.fill(rgb, (byte) 0);
        pixels.clear().put(rgb).clear();
    }

    void dispose() {
        erase();
        for (int i = 0; i < frame.length; i++) {
            if (frame[i] != 0) glDeleteFramebuffers(frame[i]);
            if (color[i] != 0) glDeleteRenderbuffers(color[i]);
            frame[i] = color[i] = 0;
        }
    }
}
