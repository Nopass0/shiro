package dev.shiro.trail;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;

import static dev.shiro.trail.Trail.*;

/** Deterministic synthetic replays, independent of the game and Fabric. */
public final class Replay {
    private static final int[] DX = {0,-1,0,1};
    private static final int[] DZ = {1,0,-1,0};
    private record Tile(int x, int z) {
        Tile move(int dir) { return new Tile(x + DX[dir], z + DZ[dir]); }
    }

    private static Guard guard(String event) {
        return new Guard(!event.equals("remote"), event.equals("published"),
            event.equals("port") ? 25565 : -1, event.equals("guest") ? 2 : 1,
            !event.equals("focus"),event.equals("menu"),!event.equals("survival"),
            !event.equals("air"),event.equals("manual"));
    }

    private static void require(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }

    private static int run(String name, String path, String event, Status expected, int heading) {
        String id = name + "@" + (heading * 90);
        var grid = new HashMap<Tile,Floor>();
        Tile start = new Tile(-7, -4), end = start;
        grid.put(start,Floor.MARK);
        for (char mark : path.toCharArray()) {
            int delta = switch(mark) {
                case 'F' -> 0;
                case 'L' -> 3;
                case 'R' -> 1;
                default -> throw new IllegalArgumentException(path);
            };
            end = end.move((heading + delta)%4);
            grid.put(end, Floor.MARK);
        }
        grid.put(end,Floor.FINISH);
        var trail = new Trail();
        double x = start.x + 0.5, z = start.z + 0.5, vx = 0, vz = 0;
        Object identity = new Object();
        Field field = (tx,y,tz) -> {
            require(y == 63, "Unexpected sampling height");
            return grid.getOrDefault(new Tile(tx,tz),Floor.BORDER);
        };
        for (int tick = 0; tick < 180; tick++) {
            String action = tick >= 3 ? event : "-";
            long time = 50_000_000L*tick;
            float yaw = heading * 90f;
            if (action.equals("camera")) yaw += 6;
            if (action.equals("deadline")) time += 10_000_000_000L;
            if (action.equals("reverse")) time = -1;
            if (action.equals("world")) identity = new Object();
            if (action.equals("wall")) grid.put(start.move(heading),Floor.UNSAFE);
            if (action.equals("fork")) grid.put(start.move(heading).move((heading+1)%4),Floor.MARK);
            Pose pose = new Pose(x,64,z,vx,vz,yaw);
            Decision decision = trail.tick(identity,guard(action),pose,field,
                tick == 0 || action.equals("toggle"),time);
            if (decision.move() == Move.NONE) {
                require(decision.status()==expected, id+" tick "+tick+" got "+decision.status()+" wanted "+expected);
                require(!trail.active(),id+" retained a session");
                if (expected == Status.ARRIVED) {
                    require(Math.hypot(x-end.x-0.5,z-end.z-0.5)<0.35,id+" stopped outside finish");
                }
                var idle = trail.tick(identity,guard("-"),pose,field,false,time+50_000_000L);
                require(idle.status()==Status.IDLE && idle.move()==Move.NONE,id+" resumed without input");
                return tick;
            }
            int direction = (heading + switch(decision.move()) {
                case FORWARD -> 0;
                case LEFT -> 3;
                case RIGHT -> 1;
                case NONE -> throw new AssertionError(id);
            }) % 4;
            // This intentionally simple inertia model is a test fixture, not
            // a reproduction of any game engine's movement implementation.
            if (!event.equals("stall")) {
                vx += DX[direction] * 0.1;
                vz += DZ[direction] * 0.1;
                x += vx;
                z += vz;
                vx *= 0.54;
                vz *= 0.54;
            }
        }
        throw new AssertionError(id+" missed the stop deadline");
    }

    private static int deniedStarts() {
        int n = 0;
        for (String reason : new String[]{"remote","port","guest","published","manual","menu","focus","air","survival"}) {
            var t = new Trail();
            Field forbidden = (x,y,z) -> { throw new AssertionError("Unexpected block query: "+reason); };
            var result = t.tick(new Object(),guard(reason),new Pose(.5,64,.5,0,0,0),forbidden,true,0);
            require(result.move()==Move.NONE && !t.active(),reason);
            n++;
        }
        for (var floor : new Floor[]{Floor.BORDER,Floor.FINISH,Floor.UNSAFE}) {
            var t = new Trail();
            var result = t.tick(new Object(),guard("-"),new Pose(.5,64,.5,0,0,0),
                (x,y,z) -> floor,true,0);
            require(result.move()==Move.NONE && !t.active(),"unmarked start");
            n++;
        }
        return n;
    }

    public static void main(String[] args) throws Exception {
        int n = 0, ticks = 0;
        for (String line : Files.readAllLines(Path.of(args[0]))) {
            if (line.isBlank() || line.stripLeading().startsWith("#")) continue;
            String[] cols = line.trim().split("\\s+");
            if (cols.length != 4) throw new IllegalArgumentException(line);
            for (int dir = 0; dir < 4; dir++) {
                ticks += run(cols[0],cols[1],cols[2],Status.valueOf(cols[3]),dir);
                n++;
            }
        }
        require(n>0,"empty replay file");
        int denied = deniedStarts();
        if (args.length == 2) {
            // Verify classfile linkage with the official Fabric interfaces and
            // temporary signatures without booting or initializing the mod.
            Class<?> bridge = Class.forName("dev.shiro.trail.ShiroTrail", false, Replay.class.getClassLoader());
            require(bridge.getDeclaredMethods().length > 1,"entrypoint is missing");
        }
        System.out.printf("Synthetic replays %d, denied starts %d, movement ticks %d%n",n,denied,ticks);
    }
}
