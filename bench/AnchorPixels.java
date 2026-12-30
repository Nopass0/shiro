package dev.shiro.motion;

import static dev.shiro.motion.Anchor.*;
import static dev.shiro.motion.AnchorCheck.*;
import static org.lwjgl.opengl.GL30.*;

/** Mesa framebuffer exercise of the actual read-only JAR. No live game needed. */
public final class AnchorPixels {
    private static void upload(FreshPixels.Scene g,byte[] rgb) {
        g.data.clear();
        for(int y=FreshPixels.H-1;y>=0;y--)for(int x=0;x<FreshPixels.W;x++) {
            int p=(y/4*W+x/4)*3;
            g.data.put(rgb[p]).put(rgb[p+1]).put(rgb[p+2]).put((byte)255);
        }
        g.upload();
    }
    private static void run(FreshPixels.Scene g){
        var b=new BookmarkMod(new BookmarkMod.Capture(),()->g.now);
        b.init();
        var s=new Studio(2150002,false);
        var c=s.origin();
        byte[] rgb=new byte[N];
        s.render(c,rgb,0,12,true);
        upload(g,rgb);
        g.toggle.push();b.step(g,g.toggle);g.toggle.down=false;
        require(b.active(),"Arm");
        g.now+=STEP;b.step(g,g.toggle);
        require(b.current()!=null && b.current().contains("центре"),"GL anchor");
        c.pitch-=.075;
        s.render(c,rgb,0,14,true);
        upload(g,rgb);
        g.now+=STEP;b.step(g,g.toggle);
        require(b.current()!=null && b.current().contains("ниже"),"Vertical convention");
        g.now+=STEP;b.step(g,g.toggle);
        require(b.current()!=null && b.current().contains("свежий"),"Wait, never old hint");
        for(int i=0;i<3;i++){g.now+=STEP;b.step(g,g.toggle);}
        require(b.cleared()&&!b.active(),"Expire");
        g.toggle.push();b.step(g,g.toggle);g.toggle.down=false;
        g.now+=STEP;b.step(g,g.toggle);
        require(b.active(),"Re-arm");
        g.width++;
        g.now+=STEP;b.step(g,g.toggle);
        require(b.cleared()&&!b.active(),"Changed viewport");
        require(g.player.turns==0 && g.options.down()==0,"Input after read");
        require(glGetError()==GL_NO_ERROR,"GL failure");
    }
    public static void main(String[] args) {
        Offscreen.exercise(()->{try(var g=new FreshPixels.Scene()){run(g);}});
        System.out.println("Read-only HUD on actual framebuffer passed");
    }
}
