package dev.shiro.trail;

import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keybinding.v1.KeyBindingHelper;

// Production Fabric 1.21.1 intermediary ABI. The build checks each referenced
// signature against the pinned public Yarn mappings. No game classes ship.
import net.minecraft.class_304;   // KeyBinding
import net.minecraft.class_310;   // MinecraftClient
import net.minecraft.class_315;   // GameOptions
import net.minecraft.class_638;   // ClientWorld
import net.minecraft.class_2246;  // Blocks
import net.minecraft.class_2338;  // BlockPos
import net.minecraft.class_2561;  // Text

public final class ShiroTrail implements ClientModInitializer {
    private final Trail trail = new Trail();
    private final TickKeys keys = new TickKeys();
    private class_304 toggle;
    private boolean disabled;

    @Override
    public void onInitializeClient() {
        // GLFW_KEY_K. A player can remap it in the regular Controls menu.
        toggle = KeyBindingHelper.registerKeyBinding(
            new class_304("key.shiro_trail.toggle", 75, "category.shiro_trail"));
        ClientTickEvents.START_CLIENT_TICK.register(this::startTick);
        ClientTickEvents.END_CLIENT_TICK.register(client -> keys.release());
    }

    /** The mod may own a single movement binding for at most one client tick. */
    static final class TickKeys {
        private class_304 owned;

        void release() {
            if (owned != null) {
                class_304 key = owned;
                owned = null;
                key.method_23481(false);
            }
        }

        boolean apply(Trail.Move move, class_315 options) {
            release();
            if (move == Trail.Move.NONE) return true;
            // Manual input has priority even if it arrived after sampling.
            if (userInput(options)) return false;
            owned = switch (move) {
                case FORWARD -> options.field_1894;
                case LEFT -> options.field_1913;
                case RIGHT -> options.field_1849;
                case NONE -> throw new IllegalStateException();
            };
            try {
                owned.method_23481(true);
                return true;
            } catch (RuntimeException | LinkageError error) {
                release();
                throw error;
            }
        }
    }

    private static boolean userInput(class_315 o) {
        return o.field_1894.method_1434() || o.field_1881.method_1434() // forward/back
            || o.field_1913.method_1434() || o.field_1849.method_1434() // left/right
            || o.field_1903.method_1434() || o.field_1832.method_1434() // jump/sneak
            || o.field_1867.method_1434() || o.field_1886.method_1434() // sprint/attack
            || o.field_1904.method_1434();                             // use
    }

    private static Trail.Floor sample(class_638 world, int x, int y, int z) {
        var feet = world.method_8320(class_2338.method_49637(x, y + 1, z));
        var head = world.method_8320(class_2338.method_49637(x, y + 2, z));
        if (!feet.method_26215() || !head.method_26215()) return Trail.Floor.UNSAFE;
        var floor = world.method_8320(class_2338.method_49637(x, y, z));
        if (floor.method_27852(class_2246.field_10421)) return Trail.Floor.MARK;
        if (floor.method_27852(class_2246.field_10205)) return Trail.Floor.FINISH;
        if (floor.method_27852(class_2246.field_10107)) return Trail.Floor.BORDER;
        return Trail.Floor.UNSAFE;
    }

    private void startTick(class_310 client) {
        if (disabled) return;
        try {
            keys.release();
            boolean requested = false;
            while (toggle.method_1436()) requested = true;
            if (!requested && !trail.active()) return;
            var player = client.field_1724;
            var world = client.field_1687;
            var server = client.method_1576();
            // Never inspect a remote world or use any server command/API.
            if (player == null || world == null || server == null
                    || !client.method_1542() || client.method_1558() != null) {
                trail.cancel(Trail.Status.PRIVATE);
                return;
            }
            var options = client.field_1690;
            var guard = new Trail.Guard(
                true, server.method_3860(), server.method_3756(),
                server.method_3760().method_14574(), client.method_1569(),
                client.field_1755 != null || client.method_1493(),
                player.method_7337(),
                player.method_5805() && player.method_24828() // alive and on ground
                    && !player.method_5765() && !player.method_31549().field_7479
                    && !player.method_5624() && !player.method_5715(),
                userInput(options));
            var velocity = player.method_18798();
            var pose = new Trail.Pose(player.method_23317(), player.method_23318(),
                player.method_23321(), velocity.field_1352, velocity.field_1350, player.method_36454());
            var result = trail.tick(world, guard, pose, (x, y, z) -> sample(world, x, y, z),
                requested, System.nanoTime());

            if (requested || result.status() != Trail.Status.GO) {
                // Action bar of this player's client only, never a chat packet.
                player.method_7353(class_2561.method_43470("Shiro · " + result.status().message), true);
            }
            if (!keys.apply(result.move(), options)) trail.cancel(Trail.Status.INTERRUPTED);
        } catch (RuntimeException | LinkageError e) {
            disabled = true;
            trail.cancel(Trail.Status.INTERRUPTED);
            keys.release();
            System.err.println("Shiro Trail disabled for this session — " + e.getClass().getName());
        }
    }
}
