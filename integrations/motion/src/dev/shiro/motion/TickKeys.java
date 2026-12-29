package dev.shiro.motion;

import net.fabricmc.fabric.api.client.keybinding.v1.KeyBindingHelper;
import net.minecraft.class_304; // KeyBinding
import net.minecraft.class_310; // MinecraftClient
import net.minecraft.class_315; // GameOptions
import net.minecraft.class_3675$class_307; // InputUtil.Type
import static org.lwjgl.glfw.GLFW.*;

/** Synthetic presses only span START_CLIENT_TICK to END_CLIENT_TICK. */
final class TickKeys {
    enum State { UP, DOWN, UNKNOWN }
    interface Physical {
        State read(class_310 client, class_304 binding);
    }

    // Consult only the particular in-game control we are about to press or
    // release. No callbacks, background input, global hooks or event injection.
    static State physical(class_310 client, class_304 binding) {
        if (!client.method_1569()) return State.UNKNOWN;
        long window = client.method_22683().method_4490();
        if (window == 0) return State.UNKNOWN;
        var key = KeyBindingHelper.getBoundKeyOf(binding);
        int code = key.method_1444();
        var type = key.method_1442();
        if (type == class_3675$class_307.field_1668 &&
                code >= GLFW_KEY_SPACE && code <= GLFW_KEY_LAST)
            return glfwGetKey(window, code) == GLFW_PRESS ? State.DOWN : State.UP;
        if (type == class_3675$class_307.field_1672 &&
                code >= GLFW_MOUSE_BUTTON_1 && code <= GLFW_MOUSE_BUTTON_LAST)
            return glfwGetMouseButton(window, code) == GLFW_PRESS ? State.DOWN : State.UP;
        return State.UNKNOWN;
    }

    private final Physical physical;
    private final class_304[] owned = new class_304[7];
    private int count;

    TickKeys(Physical physical) { this.physical = physical; }

    static Trial.Status guard(class_315 o, class_304 toggle) {
        // StickyKeyBinding.setPressed(false) does NOT undo a toggled press.
        // Never write it in that mode, and never change a player's options.
        if (!Boolean.FALSE.equals(o.method_42449().method_41753()) ||
                !Boolean.FALSE.equals(o.method_42450().method_41753())) return Trial.Status.KEYS;
        for (class_304 key : o.field_1839) {
            if (key == toggle) continue;
            if (key.method_1435(toggle)) return Trial.Status.KEYS;
            if (key.method_1434()) return Trial.Status.MANUAL;
        }
        return Trial.Status.READY;
    }

    // Called only during an explicit, focused demonstration in a private
    // creative session. Read the game's own movement controls, never OS keys.
    static Trial.Status teaching(class_315 o, class_304 trial, class_304 coach) {
        if (coach==null || coach==trial || coach.method_1435(trial) || trial.method_1435(coach) ||
                !Boolean.FALSE.equals(o.method_42449().method_41753()) ||
                !Boolean.FALSE.equals(o.method_42450().method_41753())) return Trial.Status.KEYS;
        for (class_304 k : o.field_1839) {
            if (k==coach || k==trial) continue;
            if (k.method_1435(coach) || k.method_1435(trial)) return Trial.Status.KEYS;
            if (k!=o.field_1894 && k!=o.field_1881 && k!=o.field_1913 && k!=o.field_1849 &&
                    k!=o.field_1903 && k!=o.field_1867 && k!=o.field_1832 &&
                    k.method_1434()) return Trial.Status.MANUAL;
        }
        return Trial.Status.READY;
    }
    static int sample(class_315 o) {
        return (o.field_1894.method_1434()?1:0) | (o.field_1881.method_1434()?2:0)
             | (o.field_1913.method_1434()?4:0) | (o.field_1849.method_1434()?8:0)
             | (o.field_1903.method_1434()?16:0) | (o.field_1867.method_1434()?32:0)
             | (o.field_1832.method_1434()?64:0);
    }

    boolean pending() { return count > 0; }

    Trial.Status apply(class_310 client, class_304 toggle, int mask) {
        if (pending() || (mask & ~127) != 0) throw new IllegalStateException("Invalid key transition");
        class_315 o = client.field_1690;
        Trial.Status permission = guard(o, toggle);
        if (permission != Trial.Status.READY) return permission;
        class_304[] keys = {o.field_1894, o.field_1881, o.field_1913, o.field_1849,
                            o.field_1903, o.field_1867, o.field_1832};
        for (int i = 0; i < keys.length; i++) {
            if ((mask & (1 << i)) == 0) continue;
            State state = physical.read(client, keys[i]);
            if (state == State.UNKNOWN) return Trial.Status.KEYS;
            if (state == State.DOWN || keys[i].method_1434()) return Trial.Status.MANUAL;
        }
        try {
            for (int i = 0; i < keys.length; i++) {
                if ((mask & (1 << i)) == 0) continue;
                owned[count++] = keys[i];
                keys[i].method_23481(true);
            }
            return Trial.Status.READY;
        } catch (RuntimeException | LinkageError error) {
            release(client);
            throw error;
        }
    }

    boolean release(class_310 client) {
        boolean manual = false;
        Throwable problem = null;
        while (count > 0) {
            class_304 key = owned[--count];
            owned[count] = null;
            boolean keep = false;
            try {
                keep = physical.read(client, key) == State.DOWN;
                manual |= keep;
            } catch (RuntimeException | LinkageError error) {
                problem = error;
            }
            try {
                // A physical press on this very binding may have arrived
                // during the tick. Leave it to the player's release event.
                if (!keep) key.method_23481(false);
            } catch (RuntimeException | LinkageError error) {
                problem = error;
            }
        }
        if (problem != null) throw new IllegalStateException("Key cleanup failed", problem);
        return manual;
    }
}
