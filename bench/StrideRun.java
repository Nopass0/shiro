package dev.shiro.motion;

import java.io.*;
import java.nio.file.*;
import java.util.*;
import static dev.shiro.motion.MotionCourse.*;

/** Runs the trained policy only through the exact same isolated key/tick path as the pace policy. */
public final class StrideRun {
    static final String[] METHODS={"pace","stride"};
    static final String[] HUD={"20","10","5","mixed","drop","frozen","focus","mouse","clock"};
    static final String[] SKINS={"clear","together"};
    static final class Source implements ShiroMotion.Source {
        final Stride policy;
        final Still guard;
        Source(CourseBrain.Net base,Stride.Net net,Surface surface,boolean useGuard) {
            policy=new Stride(base,net,()->surface.now);
            if(useGuard)try(var file=StrideRun.class.getResourceAsStream("/shiro/fleck.bin")) {
                if(file==null)throw new IOException("Missing overlay veto");
                guard=new Still(new DataInputStream(new BufferedInputStream(file)));
            } catch(IOException ex){throw new UncheckedIOException(ex);}
            else guard=null;
        }
        @Override public void initialize(){policy.pace.initialize();}
        @Override public void clear(){policy.clear(); if(guard!=null)guard.clear();}
        @Override public void observe(Controller.Lesson demo,int mask){throw new AssertionError();}
        @Override public void useLesson(Controller.Lesson demo){throw new AssertionError();}
        @Override public Controller.Decision next(net.minecraft.class_310 client) {
            var game=client.method_1522();
            if(game.field_1480!=W||game.field_1477!=H)return null;
            var motor=policy.pace.brain;
            if(motor.pixels==null)motor.pixels=new GamePixels();
            try {
                var rgb=motor.pixels.read(game.field_1476,game.method_30277(),W,H);
                if(guard!=null&&motor.state.steps>0){
                    boolean detail=false;
                    for(int i=3;i<rgb.length;i+=3){
                        if(rgb[i]!=rgb[0]||rgb[i+1]!=rgb[1]||rgb[i+2]!=rgb[2]){detail=true;break;}
                    }
                    if(!detail)return null;
                    if(!guard.observed(rgb,motor.last))rgb=motor.last;
                }
                // Method zero is the original controller, not a no-op version of our model.
                return policy.net==null?policy.pace.predict(rgb):policy.predict(rgb);
            } finally{motor.pixels.erase();}
        }
    }
    static void trial(Surface surface,CourseBrain.Net base,Stride.Net net,
        BufferedWriter rows,DataOutputStream latency,DataOutputStream tape,
        int seed,int start,int hud,String stream,int variant)throws IOException{
        World world=new World(new Layout(seed),start==1);
        var visual=new StillCourse.Layers(surface,seed,hud==1?4:0,tape);
        var method=new Source(base,variant==1?net:null,surface,hud==1);
        method.initialize();
        var result=drive(surface,world,method,stream,seed,visual,latency);
        method.clear();
        check(method.policy.tick==0&&method.policy.pace.history==0&&method.policy.lastJump==0,"old input");
        check(visual.painted==result.t&&visual.commands==result.commands,"observer mismatch");
        check(visual.running+result.disarmed==result.t,"accounting");
        rows.write(SKINS[hud]+","+visual.repeatTicks+","+visual.repeatActions+","+visual.overlayChange+",");
        rows.write(seed+","+start+","+stream+","+METHODS[variant]+",");
        result.write(rows);
    }

    static void run(String[] args,CourseBrain.Net base,Stride.Net net) {
        var dir=Path.of(args[2]);
        int first=Integer.parseInt(args[3]),count=Integer.parseInt(args[4]);
        check(first>=1&&count>=1&&count<=96,"range");
        try(var scene=new Surface();var out=Files.newBufferedWriter(dir.resolve("runs.csv"),StandardOpenOption.CREATE_NEW)){
            out.write("overlay,held,held_motion,hud_changed,"+HEADER);
            if(args.length==5){
                for(int hud=0;hud<2;hud++){
                    for(String stream:hud==1?HUD:STREAM){
                        var timer=new DataOutputStream[2];
                        try{
                            if(!fault(stream))for(int m=0;m<2;m++)
                                timer[m]=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(
                                    dir.resolve(SKINS[hud]+"-"+METHODS[m]+"-"+stream+".bin"),StandardOpenOption.CREATE_NEW)));
                            for(int s=first;s<first+count;s++) {
                                for(int start=fault(stream)?1:0;start<=1;start++)for(int j=0;j<2;j++){
                                    int m=(s+start+j+hud)%2;
                                    trial(scene,base,net,out,timer[m],null,s,start,hud,stream,m);
                                }
                            }
                        } finally{for(var file:timer)if(file!=null)file.close();}
                        out.flush();
                    }
                }
            } else {
                check(count==1&&args.length==8,"one trace");
                int hud=Integer.parseInt(args[5]),start=Integer.parseInt(args[7]);
                String stream=args[6];
                check((hud==1||hud==0)&&(start==0||start==1)&&List.of(hud==1?HUD:STREAM).contains(stream),"scenario");
                for(int m=0;m<2;m++)try(var tape=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(
                        dir.resolve(METHODS[m]+".bin"),StandardOpenOption.CREATE_NEW)))) {
                    trial(scene,base,net,out,null,tape,first,start,hud,stream,m);
                }
            }
        } catch(IOException ex) {throw new UncheckedIOException(ex);}
    }
    static void checkPolicy(CourseBrain.Net base,Stride.Net net) {
        var world=new World(new Layout(1060),false);
        var rgb=new byte[W*H*3];
        world.draw(rgb,W,H,11,0);
        long[] now={STEP};
        var policy=new Stride(base,net,()->now[0]);
        check(policy.predict(rgb)!=null,"first frame");
        float[] center=policy.x.clone();
        for(int i=0;i<3;i++){
            now[0]+=STEP;
            check(policy.predict(rgb)==RELEASE&&Arrays.equals(center,policy.x),"duplicate");
        }
        now[0]+=STEP;
        check(policy.predict(rgb)==null,"timeout");
        policy.clear();
        check(policy.predict(rgb)!=null,"restart");
        now[0]+=STEP*5;
        rgb[0]^=1;
        check(policy.predict(rgb)==null,"late frame");
        policy.clear();
        check(policy.predict(new byte[W*H*3])==null,"blank");
        policy.clear();
    }
    public static void main(String[] args)throws IOException {
        var base=new CourseBrain.Net(Path.of(args[0]));
        var net=new Stride.Net(Path.of(args[1]));
        constraints();checkPolicy(base,net);
        Offscreen.exercise(()->run(args,base,net));
    }
}
