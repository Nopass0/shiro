package dev.shiro.motion;

import static dev.shiro.motion.Anchor.*;
import static dev.shiro.motion.Bookmark.State;
import java.util.*;
import java.util.function.Consumer;
import net.minecraft.class_310;

/** Tests exercise the class loaded out of the candidate, never the training graph. */
public final class AnchorCheck {
    static final long STEP=50_000_000L;
    static void require(boolean ok,String reason) {
        if(!ok)throw new AssertionError(reason);
    }
    static final class Fixture extends Bridge.Game implements BookmarkMod.Source {
        final byte[] rgb=new byte[N];
        final Studio studio=new Studio(2150002,false);
        final Studio.Pose pose=studio.origin();
        final BookmarkMod reader=new BookmarkMod(this,()->now);
        int count;
        boolean invalid;
        Fixture(){reader.init();}
        public byte[] image(class_310 client) {
            require(client==this && reader.active(),"Unarmed capture");
            studio.render(pose,rgb,0,++count,true);
            onRead.run();
            return invalid?null:rgb;
        }
        public void erase(){Arrays.fill(rgb,(byte)0);}
        public void close(){erase();}
        void advance(long time) {
            now+=time;
            reader.step(this,toggle);
            for(byte v:rgb)require(v==0,"Retained image");
            require(player.turns==0,"Camera input");
            for(var k:options.move)require(k.sets==0 && k.unsets==0,"Key input");
        }
        void advance(){advance(STEP);}
        void activate() {
            toggle.push();
            int before=count;
            advance();
            require(reader.active() && before==count,"Arm does not read immediately");
            toggle.down=false;
        }
        void mark() {
            activate();
            advance();
            require(reader.active() && reader.current().contains("центре"),"Center");
        }
        void off(){
            require(!reader.active() && reader.cleared() && reader.current()==null,"Did not stop cleanly");
        }
    }
    static void singlePlayer() {
        List<Consumer<Bridge.Game>> checks=new ArrayList<>(Bridge.guards());
        // Toggle-sprint, yaw and the OS pointer are irrelevant for this
        // read-only view. No code path reads or writes these values.
        checks.subList(26,28).clear();
        checks.subList(checks.size()-2,checks.size()).clear();
        checks.add(g->g.player.ground=false);
        int attempts=0;
        for(var attack:checks) {
            var first=new Fixture();
            attack.accept(first);first.toggle.push();first.advance();first.off();
            require(first.count==0,"Capture outside private world "+attempts);
            var second=new Fixture();
            second.mark();attack.accept(second);second.advance();second.off();
            require(second.count==1,"No read after context loss");
            var third=new Fixture();
            third.mark();third.onRead=()->attack.accept(third);third.advance();third.off();
            require(third.count==2,"Post-read recheck");
            attempts++;
        }
        System.out.println("Private-world checks "+attempts*3);
    }
    static void controls() {
        var g=new Fixture();
        for(int i=0;i<12;i++)g.advance();
        require(g.count==0,"Capture while inactive");
        g.mark();
        g.options.move[0].down=true;
        g.pose.yaw+=.1;
        g.advance();
        require(g.reader.current()!=null && g.reader.current().contains("левее"),"Left");
        g.pose.yaw-=.21;
        g.advance();
        require(g.reader.current()!=null && g.reader.current().contains("правее"),"Right");
        g.toggle.push();g.advance();g.off();
        for(int i=0;i<8;i++){g.toggle.press=true;g.advance();g.off();}
        g.toggle.down=false;
        g.advance();
        g.mark();
        g.advance(250_000_000L);g.off();
        g.mark();
        g.onRead=()->g.now+=300_000_000L;
        g.advance();g.off();
        g.onRead=()->{};
        g.mark();g.server=new Bridge.Server();g.advance();g.off();
        g.mark();g.field_1687=new net.minecraft.class_638();g.advance();g.off();
        g.mark();g.invalid=true;g.advance();g.off();
        g.invalid=false;
        g.mark();g.advance(-1L);g.off();
        var t=new Fixture();
        t.mark();
        for(int i=1;i<=80;i++) t.advance();
        t.off();require(t.count>=75 && t.count<=80,"Four-second limit");
        var failed=new Fixture();
        failed.activate();
        failed.onRead=()->{throw new IllegalArgumentException("Fixture exception");};
        failed.advance();failed.off();
        failed.onRead=()->{};
        failed.toggle.push();failed.advance();failed.off();
        require(failed.count==1,"No retry after fault");
        System.out.println("HUD, focus, keys, replacement, expiry and cleanup checks passed");
    }
    static void stale() {
        var anchor=Anchor.load();
        var b=new Bookmark(anchor);
        var s=new Studio(2150002,false);
        byte[] pixels=new byte[N];
        s.render(s.origin(),pixels,0,13,true);
        require(b.frame(pixels,0)==State.FOLLOW,"First frame");
        for(int i=1;i<=3;i++) {
            require(b.frame(pixels,i*STEP)==State.WAIT && b.x()==0 && b.y()==0,"Duplicate hint");
        }
        require(b.frame(pixels,4*STEP)==State.STALE && b.cleared(),"Fourth duplicate");
        b.clear();
        require(b.frame(pixels,0)==State.FOLLOW,"First frame");
        var c=s.origin(); c.yaw+=.04;
        s.render(c,pixels,0,13,true);
        require(b.frame(pixels,200_000_000L)==State.FOLLOW,"Five hertz valid");
        require(b.frame(pixels,450_000_000L)==State.STALE && b.cleared(),"Four hertz stop");
        b.clear();s.blanket(pixels);
        require(b.frame(pixels,0)==State.LOST&& b.cleared(),"Blank");
        require(b.frame(pixels,1)==State.LOST&& b.cleared(),"No reacquisition");
        System.out.println("Stale and blank checks passed");
    }
    public static void main(String[] args) {
        singlePlayer();controls();stale();
    }
}
