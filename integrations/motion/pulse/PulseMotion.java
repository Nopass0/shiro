package dev.shiro.motion;

import java.util.Arrays;
import java.util.function.BooleanSupplier;
import java.util.function.LongSupplier;
import net.fabricmc.api.ClientModInitializer;
import net.minecraft.class_310;

/**
 * Optional release. Mirrors the immutable Fresh source to keep paired builds reproducible.
 * Corrections never run on teaching ticks or during a personalized trial.
 * Submits no input on exactly repeated RGB. A prolonged freeze cancels the trial.
 */
public final class PulseMotion implements ClientModInitializer {
    private final ShiroMotion trial;

    public PulseMotion() {
        this(new Capture(System::nanoTime), TickKeys::physical, System::nanoTime);
    }

    PulseMotion(Capture capture, TickKeys.Physical keys, LongSupplier clock) {
        trial = new ShiroMotion(capture, keys, clock);
        capture.teaching = trial::watching;
    }

    @Override public void onInitializeClient() {
        trial.onInitializeClient();
    }

    ShiroMotion trial() { return trial; }

    static final class Capture implements ShiroMotion.Source {
        static final long TIMEOUT = 200_000_000L;
        static final Controller.Decision RELEASE = new Controller.Decision(
                false, false, false, false, false, false, false, 0, 0);
        private final LongSupplier clock;
        private final byte[] previous = new byte[Controller.WIDTH * Controller.HEIGHT * 3];
        private BooleanSupplier teaching = () -> false;
        private GamePixels pixels;
        private Controller model;
        private Pulse correction;
        private boolean adapted;
        private int width, height, texture, framebuffer, repeats;
        private long seen;

        Capture(LongSupplier clock) { this.clock = clock; }

        @Override public void initialize() {
            model = Controller.load();
            correction = Pulse.load();
        }

        @Override public Controller.Decision next(class_310 client) {
            if (model == null) throw new IllegalStateException("Motion is not initialized");
            var game = client.method_1522();
            var display = client.method_22683();
            int w = game.field_1480, h = game.field_1477;
            int src = game.field_1476, color = game.method_30277();
            if (w < Controller.WIDTH || h < Controller.HEIGHT ||
                    w != game.field_1482 || h != game.field_1481 ||
                    w != display.method_4489() || h != display.method_4506()) return null;
            if (width != 0 && (w != width || h != height || framebuffer != src || texture != color))
                return null;
            if (pixels == null) pixels = new GamePixels();
            try {
                byte[] rgb;
                try {
                    rgb = pixels.read(src, color, w, h);
                } catch (IllegalStateException broken) {
                    return null;
                }
                boolean detail = false;
                for (int i=3; i<rgb.length; i+=3) {
                    if (rgb[i]!=rgb[0] || rgb[i+1]!=rgb[1] || rgb[i+2]!=rgb[2]) {
                        detail = true;
                        break;
                    }
                }
                if (!detail) return null;

                // A demonstration has its own timing, teacher labels and no
                // actuator. Do not remove duplicate observations from a lesson.
                if (teaching.getAsBoolean()) return model.tick(rgb);

                long now = clock.getAsLong();
                if (width != 0 && Arrays.equals(rgb, previous)) {
                    long age = now - seen;
                    if (age < 0 || age >= TIMEOUT || ++repeats >= 4) return null;
                    if (!adapted) correction.repeat();
                    return RELEASE;
                }
                seen = now;
                repeats = 0;
                width = w;
                height = h;
                framebuffer = src;
                texture = color;
                System.arraycopy(rgb, 0, previous, 0, rgb.length);
                var action = model.tick(rgb);
                return adapted ? action : correction.fresh(model, action);
            } finally {
                pixels.erase();
            }
        }

        @Override public void observe(Controller.Lesson demo, int mask) { model.teach(demo,mask); }
        @Override public void useLesson(Controller.Lesson demo) {
            model.useLesson(demo);
            adapted = true;
        }

        @Override public void clear() {
            Arrays.fill(previous, (byte)0);
            width = height = texture = framebuffer = repeats = 0;
            seen = 0;
            if (model != null) model.reset();
            if (correction != null) correction.clear();
            adapted = false;
            if (pixels != null) {
                GamePixels old = pixels;
                pixels = null;
                old.dispose();
            }
        }

        boolean personalized() { return adapted; }

        // Pixel and motion buffers are still empty immediately after an
        // adapted arm. The lesson remains in effect until the trial ends.
        boolean cleared() {
            if (correction != null && !correction.cleared()) return false;
            if (width != 0 || height != 0 || texture != 0 || framebuffer != 0 ||
                    repeats != 0 || seen != 0 || pixels != null) return false;
            for (byte pixel : previous) if (pixel != 0) return false;
            return true;
        }
    }
}
