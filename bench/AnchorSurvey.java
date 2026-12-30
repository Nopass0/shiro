package dev.shiro.motion;
import static dev.shiro.motion.Survey.*;
import java.io.*;
import java.util.Locale;

/** Compact simulation records. One map is shared by every variant in a paired trial. */
final class AnchorSurvey {
    private static void run(DataOutputStream out,Survey s) throws IOException {
        int covered=0,off=0;
        float pre=0,post=0;
        for(int i=0;i<TICKS;i++) {
            s.tick();
            out.writeInt(s.paired?(int)Math.min(2_000_000_000,s.spent):-1);
            pre+=s.error;
            if(s.endError<=2) covered++;
            if(s.endError>8) off++;
            post+=s.endError;
        }
        for(int n:new int[]{s.decisions,s.commands,s.useful,s.misses,s.worse,covered,off,
                s.state.ordinal(),s.rivals,s.fired,s.lastFired})
            out.writeInt(n);
        out.writeFloat(pre/TICKS);out.writeFloat(post/TICKS);
        s.stop(State.END);
        if(!s.anchor.cleared())throw new IllegalStateException("Survey did not forget");
    }
    public static void main(String[] args) throws Exception {
        int base=Integer.parseInt(args[0]), count=Integer.parseInt(args[1]);
        boolean shift=Boolean.parseBoolean(args[2]);
        var a=Anchor.load();
        Locale.setDefault(Locale.ROOT);
        int warmup=3;
        try(var o=new DataOutputStream(new BufferedOutputStream(System.out));
            var sink=new DataOutputStream(OutputStream.nullOutputStream())) {
            for(int i=-warmup;i<count;i++) {
                var scene=new Studio(base+i,shift);
                var out=i<0?sink:o;
                for(int gap:GAPS) {
                    for(var mode:Mode.values()) {
                        run(out,new Survey(scene,a,gap,1,mode,Event.SWEEP));
                    }
                }
                for(double gain:new double[]{.65,1.35})
                    run(out,new Survey(scene,a,0,gain,Mode.LEARNED,Event.SWEEP));
                for(var event:Event.values()) if(event!=Event.SWEEP)
                    run(out,new Survey(scene,a,1,1,Mode.LEARNED,event));
            }
        }
    }
}
