package dev.shiro.motion;

import java.nio.ByteBuffer;
import java.util.function.Consumer;
import net.minecraft.class_1041;
import net.minecraft.class_276;

import static org.lwjgl.opengl.GL30.*;

/** The new JAR on real offscreen color textures, with isolated Game and Key doubles. */
public final class FreshPixels {
    static final int W = 512, H = 288;
    static final long STEP = 50_000_000L;

    static void require(boolean ok, String error) {
        if (!ok) throw new AssertionError(error);
    }

    static final class Scene extends Bridge.Game implements AutoCloseable {
        final int texture = glGenTextures(), framebuffer = glGenFramebuffers();
        final FreshMotion.Capture capture = new FreshMotion.Capture(() -> now);
        final ShiroMotion worker = new FreshMotion(capture,
                (c,key) -> ((Bridge.Key)key).physical, () -> now).trial();
        int width=W,height=H,attached=texture;
        Runnable afterRead = () -> {};
        final class_276 game = new class_276() {
            @Override public int method_30277() { return attached; }
        };
        final class_1041 window = new class_1041() {
            @Override public int method_4489() { return width; }
            @Override public int method_4506() { return height; }
        };
        final ByteBuffer data = ByteBuffer.allocateDirect(W * H * 4);

        Scene() {
            game.field_1480 = game.field_1482 = W;
            game.field_1477 = game.field_1481 = H;
            game.field_1476 = framebuffer;
            glBindTexture(GL_TEXTURE_2D, texture);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W,H, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0L);
            glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
            glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,texture,0);
            require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,"scene");
            glBindFramebuffer(GL_FRAMEBUFFER,0);
            capture.initialize();
        }

        @Override public class_1041 method_22683() { return window; }
        @Override public class_276 method_1522() {
            afterRead.run();
            return game;
        }

        void upload() {
            glBindTexture(GL_TEXTURE_2D,texture);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,W,H,GL_RGBA,GL_UNSIGNED_BYTE,data.flip());
        }

        void pattern(int at) {
            data.clear();
            for (int y=0;y<H;y++) for (int x=0;x<W;x++) {
                int v=(x*3+y*7+17*at);
                data.put((byte)v).put((byte)(v*29)).put((byte)(v/2)).put((byte)255);
            }
            upload();
        }

        void blank() {
            data.clear();
            for(int i=0;i<W*H;i++) data.putInt(0);
            upload();
        }

        void begin(long delay) {
            now += delay;
            worker.start(this,toggle,options.demo);
        }

        void release() {
            worker.end(this,toggle);
            require(options.down() == 0,"stuck key after end");
        }

        void automatic() {
            toggle.push();
            begin(STEP);
            release();
            toggle.down=false;
            require(worker.active() && capture.cleared(),"did not arm cleanly");
        }

        void stopCheck() {
            require(!worker.active() && !worker.watching() && options.down()==0 &&
                    capture.cleared(),"trial did not clear");
        }

        @Override public void close() {
            capture.clear();
            glDeleteFramebuffers(framebuffer);
            glDeleteTextures(texture);
        }
    }

    static void freeze() {
        try(var g=new Scene()) {
            g.automatic();
            g.pattern(1);
            g.begin(STEP);
            g.release();
            for(int i=0;i<3;i++) {
                g.begin(STEP);
                require(g.worker.active() && g.options.down()==0 && g.player.turns==0,"stale output");
                g.release();
            }
            g.begin(STEP);
            g.release();
            g.stopCheck();
            g.pattern(2);
            g.begin(STEP);
            g.release();
            g.stopCheck();
            g.automatic();
            g.begin(STEP);
            require(g.options.down()==0 && g.player.turns==0,"old action after manual restart");
            g.release();
            g.begin(FreshMotion.Capture.TIMEOUT);
            g.release();
            g.stopCheck();
            g.automatic();
            g.begin(STEP);
            g.release();
            for(int i=0;i<4;i++) {
                g.begin(25_000_000L);
                g.release();
            }
            g.stopCheck();
        }
    }

    static void camera() {
        for(int kind=0;kind<5;kind++) {
            try(var g=new Scene()) {
                g.automatic();
                g.pattern(1);
                g.begin(STEP);
                g.release();
                switch(kind) {
                    case 0 -> g.blank();
                    case 1 -> g.attached++;
                    case 2 -> g.game.field_1480--;
                    case 3 -> g.game.field_1480 = g.game.field_1482 = --g.width;
                    default -> g.game.field_1476 = 0;
                }
                g.begin(STEP);
                g.release();
                g.stopCheck();
            }
        }
    }

    static void handoff() {
        for(Consumer<Bridge.Game> breakView : Bridge.guards()) {
            try(var g=new Scene()) {
                g.automatic();
                g.pattern(1);
                g.begin(STEP);
                g.release();
                require(g.worker.active(),"precondition");
                g.afterRead = () -> breakView.accept(g);
                g.begin(STEP);
                g.release();
                g.stopCheck();
            }
        }
        try(var g=new Scene()) {
            g.pattern(3);
            g.automatic();
            g.begin(STEP);
            g.release();
            g.mouse.x++;
            g.begin(STEP);
            g.release();
            g.stopCheck();
        }
    }

    static void lesson() {
        try(var g=new Scene()) {
            g.pattern(4);
            g.options.demo.push();
            g.begin(STEP);
            g.release();
            g.options.demo.down=false;
            require(g.worker.watching(),"missing teaching mode");
            // Deliberately show the same image for the entire demonstration.
            for(int i=0;i<Controller.Lesson.FRAMES;i++) {
                g.begin(STEP);
                require(g.options.down()==0 && g.player.turns==0 && !g.worker.active(),"acted during lesson");
                g.release();
            }
            require(g.worker.learned() && g.capture.cleared(),"repeated lesson failed");
            g.automatic();
            require(!g.worker.learned(),"lesson was not consumed");
            g.begin(STEP);
            g.release();
            g.toggle.push();
            g.begin(STEP);
            g.release();
            g.stopCheck();
        }
    }

    public static void main(String[] args) {
        Offscreen.exercise(() -> {
            freeze();
            camera();
            handoff();
            lesson();
            System.out.println("Fresh pixels: timeout, fourth repeat, 5 source faults, "+
                Bridge.guards().size()+" guard changes, mouse, clean restart, 160-frame lesson passed");
        });
    }
}
