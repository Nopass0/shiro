package dev.shiro.motion;

import java.util.function.LongSupplier;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keybinding.v1.KeyBindingHelper;
import net.minecraft.class_304;
import net.minecraft.class_310;
import net.minecraft.class_2561;

/**
 * Optional read-only landmark exercise. The only visual output is a local
 * action-bar message. No actuator, movement keys, attack or player detection.
 */
public final class BookmarkMod implements ClientModInitializer {
    interface Source {
        byte[] image(class_310 client);
        void erase();
        void close();
    }
    static final class Capture implements Source {
        private GamePixels pixels;
        private int width,height,texture,framebuffer;

        public byte[] image(class_310 c) {
            var game=c.method_1522();
            var window=c.method_22683();
            int w=game.field_1480,h=game.field_1477;
            int fb=game.field_1476,color=game.method_30277();
            if(w<Anchor.W || h<Anchor.H || w!=game.field_1482 || h!=game.field_1481 ||
                    w!=window.method_4489() || h!=window.method_4506())return null;
            if(width!=0 && (w!=width || h!=height || fb!=framebuffer || color!=texture))return null;
            if(pixels==null) pixels=new GamePixels();
            width=w;height=h;framebuffer=fb;texture=color;
            return pixels.read(fb,color,w,h);
        }
        public void erase() {
            if(pixels!=null)pixels.erase();
        }
        public void close() {
            width=height=texture=framebuffer=0;
            if(pixels!=null) {
                GamePixels old=pixels;pixels=null;old.dispose();
            }
        }
    }

    private final Source source;
    private final LongSupplier clock;
    private Bookmark bookmark;
    private Object server,world,player;
    private boolean disabled,held;
    private long start,last,notice;
    private String current;

    public BookmarkMod(){ this(new Capture(),System::nanoTime); }
    BookmarkMod(Source source, LongSupplier clock){ this.source=source; this.clock=clock; }

    @Override public void onInitializeClient() {
        try {
            init();
            var key=KeyBindingHelper.registerKeyBinding(
                new class_304("key.shiro_motion.bookmark",-1,"category.shiro_motion"));
            ClientTickEvents.START_CLIENT_TICK.register(c -> step(c,key));
        } catch(RuntimeException|LinkageError failure) {
            disabled=true;
            System.err.println("Shiro bookmark could not start. Disabled for this run.");
        }
    }
    void init(){ bookmark=new Bookmark(Anchor.load()); }
    boolean active(){return player!=null;}
    String current(){return current;}
    boolean cleared(){
        return !active()&&server==null&&world==null&&start==0&&last==0&&bookmark.cleared();
    }

    private static boolean local(class_310 c) {
        if(!c.method_1542() || c.method_1558()!=null) return false;
        var server=c.method_1576();
        return server!=null&&!server.method_3860()&&server.method_3756()==-1&&
            server.method_3760().method_14574()==1;
    }
    private boolean allowed(class_310 c,class_304 key) {
        if(!local(c)||!c.method_1569()||c.field_1755!=null||c.method_18506()!=null||
                c.method_1493()||!c.field_1729.method_1613()) return false;
        var p=c.field_1724;
        if(c.field_1687==null||p==null||c.method_1560()!=p||
                !p.method_7337()||!p.method_5805()||!p.method_24828()||
                p.method_5765()||p.method_31549().field_7479||p.method_6128()||
                p.method_6113()||p.method_6115()||p.method_5799()||p.method_5771()||
                !c.field_1690.method_31044().method_31034())return false;
        if(active() && (c.method_1576()!=server || c.field_1687!=world || p!=player))return false;
        var o=c.field_1690;
        for(var other:o.field_1839) {
            if(other==key)continue;
            if(other.method_1435(key))return false;
            // Permit the human's own four walk keys. Capture never authorizes input.
            if(other!=o.field_1894&&other!=o.field_1881&&other!=o.field_1913&&
                    other!=o.field_1849&&other.method_1434()) return false;
        }
        return true;
    }

    private void post(class_310 c,String text) {
        if(c.field_1724!=null && local(c) && c.method_1569())
            c.field_1724.method_7353(class_2561.method_43470(text),true);
    }
    private void clear() {
        server=world=player=null;start=last=notice=0;current=null;
        if(bookmark!=null)bookmark.clear();
        source.close();
    }
    private void stop(class_310 c,String text) {
        clear();
        post(c,text);
    }
    private boolean late(long now) {
        return now<last || now-last>Bookmark.GAP || now-start>=Bookmark.MAX;
    }
    void step(class_310 c,class_304 key) {
        if(disabled)return;
        try {
            boolean event=false;
            while(key.method_1436())event=true;
            boolean down=key.method_1434(), arm=event&&down&&!held;
            held=down;
            if(event&&active()){ stop(c,"Метка снята");return; }
            if(!active()&&!arm)return;
            if(!allowed(c,key)){
                stop(c,"Метка · встаньте на землю в одиночном творческом мире");return;
            }
            long now=clock.getAsLong();
            if(!active()) {
                server=c.method_1576();world=c.field_1687;player=c.field_1724;
                start=last=now;
                post(c,"Метка · выберите неподвижную деталь");
                return;
            }
            if(late(now)||!time(now)){
                stop(c,"Метка · время вышло");return;
            }
            if(!bookmark.due(now))return;
            try {
                byte[] rgb=source.image(c);
                now=clock.getAsLong();
                if(!allowed(c,key)||late(now)){
                    stop(c,"Метка · проба прервана");return;
                }
                bookmark.frame(rgb,now);
            } finally {source.erase();}
            long end=clock.getAsLong();
            if(!allowed(c,key)||end<now||late(end)||!time(end)) {
                String text=switch(bookmark.state()){
                    case LOST -> "Метка потеряна · выберите контрастную деталь";
                    case STALE -> "Метка · нет свежего кадра";
                    default -> "Метка · проба окончена";
                };
                stop(c,text);return;
            }
            last=end;
            String text=bookmark.hint();
            if(!text.equals(current) || end-notice>=1_500*Bookmark.MILLI) {
                post(c,text);notice=end;
            }
            current=text;
        } catch(RuntimeException|LinkageError error) {
            disabled=true;
            try{clear();}catch(RuntimeException|LinkageError ignored){}
            System.err.println("Shiro bookmark stopped. Disabled for this run.");
        }
    }
    private boolean time(long now){bookmark.time(now);return bookmark.ok();}
}
