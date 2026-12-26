package dev.shiro.trail;

import net.minecraft.class_304;
import net.minecraft.class_315;

/** Runs the bridge's actual tick-scoped key ownership code on synthetic keys. */
public final class BridgeKeys {
    private static final class Key extends class_304 {
        boolean down, fail;
        int presses, releases;
        Key() { super("test",0,"test"); }

        @Override public boolean method_1434() { return down; }
        @Override public void method_23481(boolean value) {
            down = value;
            if (value) presses++;
            else releases++;
            if (value && fail) throw new IllegalStateException("simulated interruption");
        }
    }

    private static void require(boolean ok, String error) {
        if (!ok) throw new AssertionError(error);
    }

    public static void main(String[] args) {
        var keys = new ShiroTrail.TickKeys();
        var options = new class_315();
        var forward = new Key();
        var left = new Key();
        var right = new Key();
        var other = new Key();
        options.field_1894 = forward;
        options.field_1913 = left;
        options.field_1849 = right;
        options.field_1881 = options.field_1903 = options.field_1832 = other;
        options.field_1867 = options.field_1886 = options.field_1904 = other;

        for (Trail.Move move : Trail.Move.values()) {
            require(keys.apply(move,options),"declined safe decision");
            require(forward.down == (move == Trail.Move.FORWARD),"wrong forward state");
            require(left.down == (move == Trail.Move.LEFT),"wrong left state");
            require(right.down == (move == Trail.Move.RIGHT),"wrong right state");
            keys.release();
            keys.release();
            require(!forward.down && !left.down && !right.down,"binding held after tick");
        }
        for (Key key : new Key[]{forward,left,right}) {
            require(key.presses == 1 && key.releases == 1,"duplicate or missed release");
        }

        left.down = true;
        require(!keys.apply(Trail.Move.FORWARD,options),"overrode manual input");
        keys.release();
        require(left.down && !forward.down,"modified player's binding");
        left.down = false;

        keys.apply(Trail.Move.RIGHT,options);
        keys.apply(Trail.Move.NONE,options);
        require(!right.down,"missed recovery after interrupted tick");

        forward.fail = true;
        try {
            keys.apply(Trail.Move.FORWARD,options);
            throw new AssertionError("test binding did not fail");
        } catch (IllegalStateException expected) {
            require(!forward.down && forward.presses == forward.releases,"failed press still held");
        }
        require(other.presses == 0 && other.releases == 0,"unrelated control modified");
        System.out.println("Synthetic key ownership, manual override and interruption checks passed");
    }
}
