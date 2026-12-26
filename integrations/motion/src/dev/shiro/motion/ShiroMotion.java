package dev.shiro.motion;

import java.util.function.LongSupplier;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keybinding.v1.KeyBindingHelper;
import net.minecraft.class_304;  // KeyBinding
import net.minecraft.class_310;  // MinecraftClient
import net.minecraft.class_2561; // Text
import dev.shiro.motion.Trial.Status;
import dev.shiro.motion.Trial.View;

/**
 * Fabric 1.21.1 client entrypoint, using the production intermediary names.
 * The build checks signatures against pinned Yarn mappings. Everything runs
 * synchronously on the client tick. Only the player's hotkey can start a run.
 */
public final class ShiroMotion implements ClientModInitializer {
    interface Source {
        void initialize();
        // null cancels this trial when a frame is missing or unstable.
        Controller.Decision next(class_310 client);
        void clear();
    }

    static final class Local implements Source {
        private Controller model;
        private GamePixels pixels;

        @Override public void initialize() {
            // Only parse and validate the bundled weights. No GL context,
            // image, model step or synthetic warm-up is needed at startup.
            model = Controller.load();
        }

        @Override public Controller.Decision next(class_310 client) {
            if (model == null) throw new IllegalStateException("Motion is not initialized");
            var game = client.method_1522();
            var window = client.method_22683();
            int w = game.field_1480, h = game.field_1477;
            if (w < Controller.WIDTH || h < Controller.HEIGHT ||
                    w != game.field_1482 || h != game.field_1481 ||
                    w != window.method_4489() || h != window.method_4506())
                return null;
            if (pixels == null) pixels = new GamePixels();
            try {
                byte[] rgb;
                try {
                    rgb = pixels.read(game.field_1476, game.method_30277(), w, h);
                } catch (IllegalStateException unsupportedFrame) {
                    return null;
                }
                // An empty read, clear color or failed transfer must not
                // authorize a command based only on recurrent model state.
                for (int i = 3; i < rgb.length; i += 3) {
                    if (rgb[i] != rgb[0] || rgb[i+1] != rgb[1] || rgb[i+2] != rgb[2])
                        return model.tick(rgb);
                }
                return null;
            } finally {
                pixels.erase();
            }
        }

        @Override public void clear() {
            if (model != null) model.reset();
            if (pixels != null) {
                GamePixels previous = pixels;
                pixels = null;
                previous.dispose();
            }
        }
    }

    private final Trial trial = new Trial();
    private final Trial.Button button = new Trial.Button();
    private final Source source;
    private final TickKeys keys;
    private final LongSupplier clock;
    private class_304 toggle;
    private boolean disabled, awaitingEnd;

    public ShiroMotion() {
        this(new Local(), TickKeys::physical, System::nanoTime);
    }

    ShiroMotion(Source source, TickKeys.Physical physical, LongSupplier clock) {
        this.source = source;
        this.keys = new TickKeys(physical);
        this.clock = clock;
    }

    @Override public void onInitializeClient() {
        try {
            source.initialize();
        } catch (RuntimeException | LinkageError error) {
            disabled = true;
            System.err.println("Shiro Motion could not load its weights. Trials are disabled.");
            return;
        }
        toggle = KeyBindingHelper.registerKeyBinding(
            new class_304("key.shiro_motion.trial", 74, "category.shiro_motion")); // J
        ClientTickEvents.START_CLIENT_TICK.register(c -> start(c, toggle));
        ClientTickEvents.END_CLIENT_TICK.register(c -> end(c, toggle));
    }

    private static View blocked(Status status) {
        return new View(null, null, null, status, false, 0, 0, 0, 0);
    }

    static View view(class_310 c, class_304 toggle) {
        if (!c.method_1542() || c.method_1558() != null) return blocked(Status.PRIVATE);
        var server = c.method_1576();
        if (server == null || server.method_3860() || server.method_3756() != -1 ||
                server.method_3760().method_14574() != 1) return blocked(Status.PRIVATE);
        if (!c.method_1569() || c.field_1755 != null || c.method_18506() != null ||
                c.method_1493() || !c.field_1729.method_1613()) return blocked(Status.FOCUS);

        var player = c.field_1724;
        if (c.field_1687 == null || player == null || c.method_1560() != player ||
                !player.method_7337() || !player.method_5805() || player.method_5765() ||
                player.method_31549().field_7479 || player.method_6128() ||
                player.method_6113() || player.method_6115() || player.method_5799() ||
                player.method_5771() || !c.field_1690.method_31044().method_31034())
            return blocked(Status.PLAYER);

        return new View(server, c.field_1687, player, TickKeys.guard(c.field_1690, toggle),
            player.method_24828(), player.method_36455(), player.method_36454(),
            c.field_1729.method_1603(), c.field_1729.method_1604());
    }

    boolean active() { return trial.running(); }

    void start(class_310 c, class_304 key) {
        if (disabled) return;
        try {
            boolean event = false;
            while (key.method_1436()) event = true;
            boolean request = button.edge(key.method_1434(), event, active());
            if (awaitingEnd || keys.pending() || (request && active())) {
                stop(c, Status.STOP);
                return;
            }
            if (!active()) {
                if (!request) return;
                // No capture on the arming edge. A subsequent tick must
                // independently see the same private world and view.
                post(c, trial.arm(view(c, key), clock.getAsLong()));
                awaitingEnd = active();
                return;
            }
            awaitingEnd = true;
            View before = view(c, key);
            long now = clock.getAsLong();
            Status status = trial.check(before, now);
            if (status != Status.READY) {
                stop(c, status);
                return;
            }
            if (!trial.due(now)) return;
            Controller.Decision decision = source.next(c);
            if (decision == null) {
                stop(c, Status.FRAME);
                return;
            }
            View after = view(c, key);
            now = clock.getAsLong();
            status = trial.check(after, now);
            if (status != Status.READY) {
                stop(c, status);
                return;
            }
            Trial.Order order = trial.commit(after, decision, now);
            status = keys.apply(c, key, order.keys());
            if (status != Status.READY) {
                stop(c, status);
                return;
            }
            if (after.pitch() != order.pitch()) c.field_1724.method_36457(order.pitch());
            if (after.yaw() != order.yaw()) c.field_1724.method_36456(order.yaw());
        } catch (RuntimeException | LinkageError error) {
            fail(c);
        }
    }

    void end(class_310 c, class_304 key) {
        if (disabled || !active()) return;
        awaitingEnd = false;
        try {
            boolean manual = keys.release(c);
            Status status = manual ? Status.MANUAL : trial.check(view(c, key), clock.getAsLong());
            if (status != Status.READY) stop(c, status);
        } catch (RuntimeException | LinkageError error) {
            fail(c);
        }
    }

    private void stop(class_310 c, Status status) {
        awaitingEnd = false;
        trial.clear();
        try {
            keys.release(c);
        } finally {
            source.clear();
        }
        post(c, status);
    }

    private void fail(class_310 c) {
        disabled = true;
        try {
            stop(c, Status.FAULT);
        } catch (RuntimeException | LinkageError ignored) {
            // A broken dependency must not leave another tick armed.
        }
    }

    private static void post(class_310 c, Status status) {
        if (c.field_1724 != null && c.method_1542() && c.method_1558() == null && c.method_1569())
            c.field_1724.method_7353(class_2561.method_43470("Shiro · " + status.message), true);
    }
}
