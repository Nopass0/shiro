package dev.shiro.trail;

/**
 * Bounded local navigation. Coordinates are sampled from the client once per
 * tick. A decision is valid for this tick alone. There is no path to a world
 * mutation, chat, a server command or global input in this interface.
 */
final class Trail {
    enum Floor { BORDER, MARK, FINISH, UNSAFE }
    enum Move { NONE, FORWARD, LEFT, RIGHT }
    enum Status {
        IDLE(""), GO("Маршрут начат"), ARRIVED("Финиш"),
        STOP("Остановлено"), LIMIT("Конец короткого прохода"),
        PRIVATE("Нужен закрытый одиночный мир"),
        INTERRUPTED("Управление возвращено игроку"),
        START("Встаньте в центр салатовой плитки и смотрите вдоль оси"),
        TRACK("Проверьте разметку, края и свободное место"),
        BRANCH("Нужен ровно один следующий маркер"),
        DRIFT("Отклонение от маршрута");

        final String message;
        Status(String message) { this.message = message; }
    }

    record Decision(Move move, Status status) {}
    record Guard(boolean local, boolean published, int lanPort, int playerCount,
                 boolean focused, boolean inMenu, boolean creative, boolean onFoot,
                 boolean manual) {
        Status reason() {
            if (!local || published || lanPort != -1 || playerCount != 1) {
                return Status.PRIVATE;
            }
            if (!focused || inMenu || !creative || !onFoot || manual) {
                return Status.INTERRUPTED;
            }
            return Status.GO;
        }
    }

    record Pose(double x, double y, double z, double vx, double vz, float yaw) {
        boolean plausible() {
            return Double.isFinite(x) && Double.isFinite(y) && Double.isFinite(z)
                && Double.isFinite(vx) && Double.isFinite(vz) && Float.isFinite(yaw)
                && Math.abs(x) < 30_000_000 && Math.abs(z) < 30_000_000
                && Math.abs(y) < 4096 && Math.hypot(vx, vz) <= 0.32;
        }
    }

    @FunctionalInterface
    interface Field {
        Floor cell(int x, int y, int z);
    }

    private record Tile(int x, int z) {
        Tile shift(int dx, int dz) { return new Tile(x + dx, z + dz); }
        double distance(double px, double pz) {
            return Math.hypot(x + 0.5 - px, z + 0.5 - pz);
        }
    }

    private static final int[] DX = {0, -1, 0, 1};
    private static final int[] DZ = {1, 0, -1, 0};
    private static final int MAX_TICKS = 140;
    private static final int MAX_STEPS = 12;
    private static final long MAX_NANOS = 8_000_000_000L;
    private static final Decision IDLE = new Decision(Move.NONE, Status.IDLE);

    private Object world;
    private Tile previous, current, next;
    private int facing, floorY, ticks, steps, legTicks;
    private long start;
    private Move motion = Move.NONE;

    boolean active() { return world != null; }

    Decision cancel(Status status) {
        world = null;
        previous = current = next = null;
        motion = Move.NONE;
        return new Decision(Move.NONE, status);
    }

    private boolean safe(Field field, Tile tile) {
        // A marked tile needs a complete one-block protective border. Even
        // a single unknown block, liquid or obstruction fails closed.
        for (int x = tile.x - 1; x <= tile.x + 1; x++) {
            for (int z = tile.z - 1; z <= tile.z + 1; z++) {
                if (field.cell(x, floorY, z) == Floor.UNSAFE) return false;
            }
        }
        return true;
    }

    private Floor at(Field field, Tile tile) {
        return field.cell(tile.x, floorY, tile.z);
    }

    private Status choose(Field field) {
        if (at(field, current) == Floor.FINISH) return Status.ARRIVED;
        if (steps >= MAX_STEPS) return Status.LIMIT;
        for (int turn = -1; turn <= 1; turn++) {
            int dir = (facing + turn + 4) % 4;
            Tile candidate = current.shift(DX[dir], DZ[dir]);
            if (candidate.equals(previous)) continue;
            Floor mark = at(field, candidate);
            if (mark != Floor.MARK && mark != Floor.FINISH) continue;
            if (next != null) return Status.BRANCH;
            next = candidate;
            motion = turn == 0 ? Move.FORWARD : turn < 0 ? Move.LEFT : Move.RIGHT;
        }
        if (next == null) return Status.BRANCH;
        legTicks = 0;
        return Status.GO;
    }

    Decision tick(Object worldId, Guard guard, Pose pose, Field field, boolean toggle, long now) {
        if (active() && toggle) return cancel(Status.STOP);
        if (!active() && !toggle) return IDLE;
        if (worldId == null || (active() && world != worldId)) return cancel(Status.INTERRUPTED);
        Status allowed = guard.reason();
        if (allowed != Status.GO) return cancel(allowed);
        if (!pose.plausible()) return cancel(Status.DRIFT);

        if (!active()) {
            facing = Math.floorMod(Math.round(pose.yaw / 90f), 4);
            floorY = (int)Math.floor(pose.y) - 1;
            current = new Tile((int)Math.floor(pose.x), (int)Math.floor(pose.z));
            if (current.distance(pose.x, pose.z) > 0.23 || Math.hypot(pose.vx, pose.vz) > 0.035
                    || at(field, current) != Floor.MARK) return cancel(Status.START);
            start = now;
            world = worldId;
            ticks = steps = legTicks = 0;
        }
        if (++ticks > MAX_TICKS || now - start > MAX_NANOS || now - start < 0) {
            return cancel(Status.LIMIT);
        }
        if (Math.abs(Math.IEEEremainder(pose.yaw - facing * 90., 360.)) > 2.0
                || Math.abs(pose.y - (floorY + 1.)) > 0.025) return cancel(Status.DRIFT);

        if (next != null && next.distance(pose.x, pose.z) <= 0.34
                && next.distance(pose.x + pose.vx, pose.z + pose.vz) <= 0.21) {
            previous = current;
            current = next;
            next = null;
            steps++;
        }
        if (!safe(field, current) || at(field, current) == Floor.BORDER) return cancel(Status.TRACK);
        if (next == null) {
            Status status = choose(field);
            if (status != Status.GO) return cancel(status);
        }
        if (!safe(field, next) || at(field, next) == Floor.BORDER) return cancel(Status.TRACK);

        // The glider used for Rust training and a walking player have different
        // physics. Stop if this client has left the marked segment or stalls.
        int dx = next.x - current.x, dz = next.z - current.z;
        double x = pose.x - current.x - 0.5, z = pose.z - current.z - 0.5;
        double along = x * dx + z * dz, lateral = z * dx - x * dz;
        if (Math.abs(lateral) > 0.38 || along < -0.34 || along > 1.25 || ++legTicks > 16) {
            return cancel(Status.DRIFT);
        }
        return new Decision(motion, Status.GO);
    }
}
