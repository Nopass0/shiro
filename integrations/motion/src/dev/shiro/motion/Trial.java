package dev.shiro.motion;

/** Tick policy for an explicitly armed trial. Nothing is stored beyond this run. */
final class Trial {
    static final int FORWARD = 1, BACK = 2, LEFT = 4, RIGHT = 8;
    static final int JUMP = 16, SPRINT = 32, SNEAK = 64;
    static final long SECOND = 1_000_000_000L;
    static final int MAX_TICKS = 160;
    static final long MAX_TIME = 8 * SECOND;
    private static final long GAP = 350_000_000L;
    private static final int JUMP_GUARD = 9;

    enum Status {
        READY("Проба на 8 с. Двигайте мышью для остановки"),
        TEACH("Покажите движение за 8 с. Ведёте вы. Повторное нажатие отменит показ"),
        LEARNED("Показ принят на одну пробу. Отпустите управление и запустите пробу"),
        ADAPTED("Пробую с учётом показа. Двигайте мышью для остановки"),
        FORGOT("Показ стёрт"),
        STOP("Проба остановлена"),
        DONE("Проба закончена"),
        PRIVATE("Нужен одиночный мир без LAN"),
        FOCUS("Вернитесь в игру и закройте меню"),
        PLAYER("Встаньте на землю в творческом режиме от первого лица"),
        KEYS("Нужны свободные клавиши и удержание бега и приседания"),
        CHANGED("Игрок или мир сменился"),
        MANUAL("Управление у вас"),
        SLOW("Проба остановлена из-за задержки"),
        FRAME("Нет стабильного кадра игры. Запустите пробу заново"),
        FAULT("Проба недоступна в этом запуске игры");

        final String message;
        Status(String message) { this.message = message; }
    }

    // A press must start in a valid tick. Holding the key through a stop or a
    // GUI transition cannot re-arm. A short tap between ticks can still cancel.
    static final class Button {
        private boolean held;
        boolean edge(boolean down, boolean event, boolean running) {
            boolean hit = event && (running || down && !held);
            held = down;
            return hit;
        }
    }

    record View(Object server, Object world, Object player, Status guard, boolean grounded,
                float pitch, float yaw, double mouseX, double mouseY) {}
    record Order(int keys, float pitch, float yaw) {}

    private View first;
    private float pitch, yaw;
    private long start, last;
    private int ticks, lastJump;
    private boolean jumping;

    boolean running() { return first != null; }

    void clear() {
        first = null;
        start = last = 0;
        pitch = yaw = 0;
        ticks = lastJump = 0;
        jumping = false;
    }

    Status check(View v, long now) {
        if (v.guard != Status.READY) return v.guard;
        if (!Double.isFinite(v.mouseX) || !Double.isFinite(v.mouseY) ||
                !Float.isFinite(v.pitch) || !Float.isFinite(v.yaw) ||
                Math.abs(v.pitch) > 90) return Status.MANUAL;
        if (!running()) return v.grounded ? Status.READY : Status.PLAYER;
        if (v.server != first.server || v.world != first.world || v.player != first.player)
            return Status.CHANGED;
        if (ticks >= MAX_TICKS || now - start >= MAX_TIME) return Status.DONE;
        if (now - last < 0 || now - last > GAP) return Status.SLOW;
        // A camera edit from a mouse, controller or another mod wins. No
        // cursor repositioning, drift correction or retry after cancellation.
        if (v.mouseX != first.mouseX || v.mouseY != first.mouseY ||
                v.pitch != pitch || v.yaw != yaw) return Status.MANUAL;
        return Status.READY;
    }

    Status arm(View v, long now) {
        if (running()) throw new IllegalStateException("Trial already active");
        Status status = check(v, now);
        if (status == Status.READY) {
            first = v;
            start = last = now;
            pitch = v.pitch;
            yaw = v.yaw;
        }
        return status;
    }

    // Catch-up ticks can reuse the same rendered frame. Never integrate the
    // camera several times from a single immediate burst of client ticks.
    boolean due(long now) { return running() && now - last >= 20_000_000L; }

    Order commit(View v, Controller.Decision d, long now) {
        if (!due(now) || check(v, now) != Status.READY)
            throw new IllegalStateException("Motion outside a valid tick");
        if (!Float.isFinite(d.pitchDelta()) || !Float.isFinite(d.yawDelta()))
            throw new IllegalArgumentException("Non-finite rotation");
        int bits = 0;
        if (d.forward() != d.back()) bits |= d.forward() ? FORWARD : BACK;
        if (d.left() != d.right()) bits |= d.left() ? LEFT : RIGHT;
        if (d.sneak()) bits |= SNEAK;
        else if (d.sprint() && (bits & FORWARD) != 0) bits |= SPRINT;

        // Repeated jump edges can switch a creative player to flight. Allow a
        // held jump but reject a second edge too soon, including after arming.
        ticks++;
        if (d.jump() && !jumping && ticks - lastJump >= JUMP_GUARD && v.grounded) {
            jumping = true;
            lastJump = ticks;
        }
        if (!d.jump()) jumping = false;
        if (jumping) bits |= JUMP;
        pitch = clamp(v.pitch + clamp(d.pitchDelta(), 9), 90);
        yaw = v.yaw + clamp(d.yawDelta(), 14);
        last = now;
        return new Order(bits, pitch, yaw);
    }

    private static float clamp(float value, float max) {
        return Math.max(-max, Math.min(max, value));
    }
}
