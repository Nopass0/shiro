package dev.shiro.motion;

import java.util.List;
import java.util.function.Consumer;
import net.minecraft.*;
import static dev.shiro.motion.Trial.*;

/**
 * Tests the actual client tick methods with temporary signature doubles. No
 * window or GLFW calls. The game objects exist only in the compiler classpath.
 */
public final class Bridge {
    private static void require(boolean ok, String reason) {
        if (!ok) throw new AssertionError(reason);
    }

    private static final class Key extends class_304 {
        boolean down, press, conflict, pressFailure, releaseFailure;
        TickKeys.State physical = TickKeys.State.UP;
        int sets, unsets;
        Key() { super("test", 0, "test"); }
        void push() { down = press = true; }
        @Override public boolean method_1436() { boolean queued = press; press = false; return queued; }
        @Override public boolean method_1435(class_304 other) { return conflict; }
        @Override public boolean method_1434() { return down; }
        @Override public void method_23481(boolean value) {
            down = value;
            if (value) sets++;
            else unsets++;
            if (value ? pressFailure : releaseFailure) throw new IllegalStateException("key");
        }
    }
    private static final class Player extends class_746 {
        final class_1656 abilities = new class_1656();
        boolean creative = true, alive = true, ground = true;
        boolean vehicle, elytra, sleep, use, water, lava;
        float pitch = -17, yaw = 10;
        int turns, notices;
        @Override public class_1656 method_31549() { return abilities; }
        @Override public boolean method_7337() { return creative; }
        @Override public boolean method_5805() { return alive; }
        @Override public boolean method_5765() { return vehicle; }
        @Override public boolean method_24828() { return ground; }
        @Override public boolean method_5771() { return lava; }
        @Override public boolean method_5799() { return water; }
        @Override public float method_36455() { return pitch; }
        @Override public float method_36454() { return yaw; }
        @Override public void method_36457(float value) { turns++; pitch = value; }
        @Override public void method_36456(float value) { turns++; yaw = value; }
        @Override public boolean method_6128() { return elytra; }
        @Override public boolean method_6115() { return use; }
        @Override public boolean method_6113() { return sleep; }
        @Override public void method_7353(class_2561 text, boolean overlay) {
            require(overlay, "not an action bar");
            notices++;
        }
    }
    private static final class Server extends class_1132 {
        boolean lan;
        int port = -1, players = 1;
        @Override public boolean method_3860() { return lan; }
        @Override public int method_3756() { return port; }
        @Override public class_3324 method_3760() {
            return new class_3324() {
                @Override public int method_14574() { return players; }
            };
        }
    }
    private static final class Cursor extends class_312 {
        double x = 10, y = 20;
        boolean locked = true;
        @Override public boolean method_1613() { return locked; }
        @Override public double method_1603() { return x; }
        @Override public double method_1604() { return y; }
    }
    private static final class Option extends class_7172 {
        boolean toggled;
        @Override public Object method_41753() { return toggled; }
    }
    private static final class Options extends class_315 {
        final Key hotkey = new Key(), other = new Key(), demo = new Key();
        final Key[] move = new Key[7];
        final Option sneak = new Option(), sprint = new Option();
        boolean first = true;
        Options() {
            field_1839 = new class_304[10];
            for (int i = 0; i < move.length; i++) field_1839[i] = move[i] = new Key();
            field_1839[7] = hotkey;
            field_1839[8] = other;
            field_1839[9] = demo;
            field_1894 = move[0];
            field_1881 = move[1];
            field_1913 = move[2];
            field_1849 = move[3];
            field_1903 = move[4];
            field_1867 = move[5];
            field_1832 = move[6];
        }
        @Override public class_7172 method_42449() { return sneak; }
        @Override public class_7172 method_42450() { return sprint; }
        @Override public class_5498 method_31044() {
            return new class_5498() {
                @Override public boolean method_31034() { return first; }
            };
        }
        int down() {
            int bits = 0;
            for (int i = 0; i < 7; i++) if (move[i].down) bits |= 1 << i;
            return bits;
        }
    }

    private static final class Game extends class_310 implements ShiroMotion.Source {
        final Player player = new Player();
        final Cursor mouse = new Cursor();
        final Options options = new Options();
        final Key toggle = options.hotkey;
        Server server = new Server();
        boolean single = true, focus = true, paused;
        class_642 remote;
        class_4071 overlay;
        class_1297 camera = player;
        int reads, resets, observations, lessons;
        long now = 1;
        Runnable onRead = () -> {};
        final ShiroMotion mod = new ShiroMotion(this, (c,k) -> ((Key) k).physical, () -> now);
        Controller.Decision next = new Controller.Decision(true, false, true, false,
            true, true, false, 0.5f, -2.5f);

        Game() {
            field_1724 = player;
            field_1687 = new class_638();
            field_1729 = mouse;
            field_1690 = options;
        }
        @Override public class_4071 method_18506() { return overlay; }
        @Override public class_1132 method_1576() { return server; }
        @Override public class_642 method_1558() { return remote; }
        @Override public boolean method_1542() { return single; }
        @Override public boolean method_1569() { return focus; }
        @Override public boolean method_1493() { return paused; }
        @Override public class_1297 method_1560() { return camera; }

        @Override public void initialize() {}
        @Override public Controller.Decision next(class_310 c) {
            require((mod.active() ^ mod.watching()) && c == this, "capture without arm");
            reads++;
            onRead.run();
            return next;
        }
        @Override public void observe(Controller.Lesson lesson, int mask) {
            require(mod.watching() && !mod.active(), "teaching during control");
            observations++;
            lesson.observe(new float[7],mask);
        }
        @Override public void useLesson(Controller.Lesson lesson) {
            require(lesson.ready() && mod.active(), "premature use");
            require(lesson.bias(0)>0 && lesson.bias(1)<0, "unexpected movement adjustment");
            lessons++;
        }
        @Override public void clear() { resets++; }

        void teachStep() { now += 50_000_000; mod.start(this,toggle,options.demo); finish(); }
        void show() {
            options.demo.push();
            teachStep();
            options.demo.down=false;
        }

        void start() { now += 50_000_000; mod.start(this, toggle); }
        void finish() { mod.end(this, toggle); }
        void step() { start(); finish(); }
        void arm() {
            int earlier = reads;
            toggle.push();
            step();
            require(mod.active() && earlier == reads, "arming");
            toggle.down = false;
        }
    }

    private static List<Consumer<Game>> guards() {
        return List.of(g -> g.single = false, g -> g.remote = new class_642(),
            g -> g.server = null, g -> g.server.lan = true, g -> g.server.port = 0,
            g -> g.server.port = 25565, g -> g.server.players = 0, g -> g.server.players = 2,
            g -> g.focus = false, g -> g.field_1755 = new class_437(),
            g -> g.overlay = new class_4071(), g -> g.paused = true, g -> g.mouse.locked = false,
            g -> g.field_1687 = null, g -> g.field_1724 = null, g -> g.camera = null,
            g -> g.player.creative = false, g -> g.player.alive = false,
            g -> g.player.vehicle = true, g -> g.player.abilities.field_7479 = true,
            g -> g.player.elytra = true, g -> g.player.sleep = true, g -> g.player.use = true,
            g -> g.player.water = true, g -> g.player.lava = true, g -> g.options.first = false,
            g -> g.options.sneak.toggled = true, g -> g.options.sprint.toggled = true,
            g -> g.options.other.conflict = true, g -> g.options.other.down = true,
            g -> g.player.yaw = Float.NaN, g -> g.mouse.x = Double.POSITIVE_INFINITY);
    }

    private static void guardsAndRaces() {
        for (Consumer<Game> invalidate : guards()) {
            var g = new Game();
            invalidate.accept(g);
            g.toggle.push();
            g.step();
            require(!g.mod.active() && g.reads == 0 && g.options.down() == 0, "unsafe arm");
            g = new Game();
            g.arm();
            invalidate.accept(g);
            g.step();
            require(!g.mod.active() && g.reads == 0 && g.resets == 1, "read after stop");
            var late = new Game();
            late.arm();
            late.onRead = () -> invalidate.accept(late);
            late.step();
            require(!late.mod.active() && late.reads == 1 && late.player.turns == 0 &&
                    late.resets == 1 && late.options.down() == 0, "late input");
        }
        for (Consumer<Game> change : List.<Consumer<Game>>of(
                g -> g.server = new Server(), g -> g.field_1687 = new class_638(),
                g -> g.field_1724 = (Player)(g.camera = new Player()),
                g -> g.mouse.x += .1, g -> g.mouse.y += .1, g -> g.player.yaw += .01f,
                g -> g.player.pitch -= .1f, g -> g.now += 500_000_000L)) {
            var g = new Game();
            g.arm();
            change.accept(g);
            g.step();
            require(!g.mod.active() && g.reads == 0 && g.player.turns == 0, "changed control");
        }
    }

    private static void normal() {
        Game g = new Game();
        for (int i = 0; i < 10; i++) g.step();
        require(!g.mod.active() && g.reads == 0 && g.player.notices == 0, "idle");
        g.arm();
        for (int i = 1; i <= 12; i++) {
            g.start();
            require(g.options.down() == (FORWARD | LEFT | SPRINT | (i >= 9 ? JUMP : 0)),
                    "simultaneous controls");
            require(g.player.pitch == -17 + i * .5f && g.player.yaw == 10 - i * 2.5f,
                    "signed pitch/yaw");
            g.finish();
            require(g.options.down() == 0 && g.mod.active(), "key leakage");
        }
        g.toggle.push();
        g.step();
        require(!g.mod.active() && g.reads == 12 && g.resets == 1, "cancel");
        g.toggle.push();
        g.step();
        require(!g.mod.active(), "held hotkey restarted");
        g.toggle.down = false;
        g.step();
        g.arm();
        g.step();
        g.next = new Controller.Decision(false, true, false, true, false, false, true, 0, 0);
        g.start();
        require(g.options.down() == (BACK | RIGHT | SNEAK), "second run or reverse movement");
        g.finish();
        require(g.options.other.sets == 0 && g.options.other.unsets == 0 &&
            g.toggle.sets == 0 && g.toggle.unsets == 0, "unrelated binding changed");

        var limited = new Game();
        limited.arm();
        for (int i = 0; i < 180; i++) limited.step();
        require(!limited.mod.active() && limited.reads == 159 && limited.options.down() == 0,
                "8-second expiry");
        limited.arm();
        limited.step();
        require(limited.mod.active() && limited.reads == 160, "fresh arm after expiry");
        var airborne = new Game();
        airborne.player.ground = false;
        airborne.toggle.push();
        airborne.step();
        require(!airborne.mod.active() && airborne.reads == 0, "start while airborne");
    }

    private static void interrupts() {
        for (int i = 0; i < 7; i++) {
            Game g = new Game();
            g.arm();
            Key manual = g.options.move[i];
            manual.down = true;
            g.step();
            require(!g.mod.active() && g.reads == 0 && manual.down && manual.unsets == 0,
                    "manual input lost");
        }
        Game g = new Game();
        g.arm();
        g.start();
        g.options.move[2].physical = TickKeys.State.DOWN;
        g.finish();
        require(!g.mod.active() && g.options.down() == LEFT && g.options.move[2].unsets == 0,
                "manual input on owned binding lost");
        for (var value : List.of(TickKeys.State.DOWN, TickKeys.State.UNKNOWN)) {
            g = new Game();
            g.arm();
            g.options.move[2].physical = value;
            g.step();
            require(!g.mod.active() && g.options.move[0].sets == 0 && g.player.turns == 0,
                    "unsafe physical input");
        }
        g = new Game();
        g.arm();
        g.start();
        g.start(); // The preceding tick exited before END_CLIENT_TICK.
        require(!g.mod.active() && g.options.down() == 0 && g.reads == 1, "interrupted tick");
        g = new Game();
        g.arm();
        g.next = new Controller.Decision(false,false,false,false,false,false,false,0,0);
        g.start();
        g.start();
        require(!g.mod.active() && g.reads == 1, "interrupted neutral tick");
        g = new Game();
        g.arm();
        g.next = null;
        g.step();
        require(!g.mod.active() && g.resets == 1 && g.player.turns == 0, "missing frame");
        g.arm();
        g.next = new Controller.Decision(true,false,false,false,false,false,false,0,0);
        g.step();
        require(g.mod.active() && g.reads == 2, "fresh retry after frame loss");
        g = new Game();
        g.arm();
        g.options.move[2].pressFailure = true;
        g.step();
        require(!g.mod.active() && g.options.down() == 0 && g.player.turns == 0, "partial press");
        g = new Game();
        g.arm();
        g.options.move[2].releaseFailure = true;
        g.step();
        require(!g.mod.active() && g.options.down() == 0 && g.options.move[0].unsets == 1,
                "release loop stopped on an exception");

        g = new Game();
        g.arm();
        g.onRead = () -> { throw new UnsatisfiedLinkError("synthetic GL fault"); };
        g.step();
        g.toggle.push();
        g.step();
        require(g.reads == 1 && g.resets == 1 && !g.mod.active() && g.options.down() == 0,
                "continued after unavailable capture");
        var slow = new Game();
        slow.arm();
        slow.onRead = () -> slow.now += 500_000_000L;
        slow.step();
        require(!slow.mod.active() && slow.options.down() == 0 && slow.player.turns == 0,
                "stale command");
    }

    private static Game demonstrated() {
        var g = new Game();
        g.show();
        require(g.mod.watching() && !g.mod.active() && g.reads==0,"premature capture");
        g.options.move[0].down=true;
        for(int i=0;i<160;i++) {
            g.options.move[4].down=i%12==1;
            g.mouse.x+=1;
            g.player.yaw+=.1f;
            g.teachStep();
            require(!g.mod.active() && g.player.turns==0 && g.options.move[0].down,
                    "demonstration changed input");
            for(Key key:g.options.move)
                require(key.sets==0 && key.unsets==0,"demonstration pressed or released");
        }
        g.options.move[0].down=false;
        g.options.move[4].down=false;
        require(!g.mod.watching() && g.mod.learned() && g.lessons==0 &&
                g.reads==160 && g.observations==160,"demo didn't commit");
        for(int i=0;i<20;i++) g.teachStep();
        require(g.reads==160 && g.mod.learned() && !g.mod.active(),"captured while idle");
        return g;
    }

    private static void teaching() {
        Game g=demonstrated();
        g.toggle.push();
        g.teachStep();
        g.toggle.down=false;
        require(g.mod.active() && !g.mod.learned() && g.lessons==1,"demo not consumed");
        g.teachStep();
        g.mouse.x++;
        g.teachStep();
        require(!g.mod.active() && g.options.down()==0 && g.reads==161,"manual override");
        g.arm();
        require(g.lessons==1,"lesson must be single-use");
        g=demonstrated();
        g.show();
        require(!g.mod.learned() && !g.mod.watching(),"explicit discard");
        g=demonstrated();
        g.server=new Server();
        g.toggle.push();
        g.teachStep();
        require(!g.mod.learned() && !g.mod.active() && g.lessons==0,"crossed worlds");
        g=demonstrated();
        g.now+=61*SECOND;
        g.teachStep();
        require(!g.mod.learned(),"stale lesson");
        g=new Game();
        g.show();
        g.toggle.push();
        g.teachStep();
        require(!g.mod.watching() && !g.mod.active() && g.reads==0,"trial key must cancel");
        g=new Game();
        g.toggle.push();
        g.show();
        require(!g.mod.watching() && !g.mod.active(),"conflicting commands");
        for (Consumer<Game> invalid : guards()) {
            Game blocked=new Game();
            invalid.accept(blocked);
            blocked.show();
            require(!blocked.mod.watching() && blocked.reads==0,"invalid lesson started");
            Game late=new Game();
            late.show();
            late.onRead=()->invalid.accept(late);
            late.teachStep();
            require(!late.mod.watching() && !late.mod.active() &&
                    late.observations==0 && late.player.turns==0,"late guard bypass");
        }
        System.out.println("Demo, one-use, expiry, cancellation and all late guards passed");
    }

    public static void main(String[] args) throws Exception {
        Class.forName("dev.shiro.motion.ShiroMotion", true, Bridge.class.getClassLoader());
        if (args.length == 1 && args[0].equals("bad-weights")) {
            var entry = new ShiroMotion();
            entry.onInitializeClient(); // Must return before registering any callbacks.
            Game g = new Game();
            g.toggle.push();
            entry.start(g, g.toggle);
            require(!entry.active() && g.reads == 0 && g.player.notices == 0, "bad weights active");
            System.out.println("Failed weight load isolated");
            return;
        }
        // No GL natives are present on the build classpath. Initialization
        // must still load the actual weights without touching graphics.
        var local = new ShiroMotion.Local();
        local.initialize();
        local.clear();
        guardsAndRaces();
        normal();
        interrupts();
        teaching();
        System.out.println("Bridge passed " + guards().size() +
            " blockers at arm, before read and between observation and application");
        System.out.println("Simultaneous keys, manual takeover, failure cleanup and timing checks passed");
    }
}
