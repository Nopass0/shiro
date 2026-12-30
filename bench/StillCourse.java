package dev.shiro.motion;

import java.io.*;
import java.nio.file.*;
import java.util.Arrays;
import static dev.shiro.motion.MotionCourse.*;

/**
 * A second texture upload draws independent UI over the 128x72 observation.
 * Game physics and controllers are not told about the overlays or the freeze.
 */
public final class StillCourse {
    static final String[] SKINS={"clear","clock","dial","wind","together"};
    static final String[] MODES={"20","10","5","mixed","frozen","focus","mouse"};
    static final String[] METHODS={"exact","still","fleck"};
    static final int[] GLYPHS={
        0b111_101_101_101_111,0b010_110_010_010_111,0b111_001_111_100_111,
        0b111_001_111_001_111,0b101_101_111_001_001,0b111_100_111_001_111,
        0b111_100_111_101_111,0b111_001_001_001_001,0b111_101_111_101_111,
        0b111_101_111_001_111
    };
    static void dot(byte[] p,int x,int y,int c) {
        if(x<0||x>=W||y<0||y>=H)return;
        int i=(y*W+x)*3;
        p[i]=(byte)(c>>16);p[i+1]=(byte)(c>>8);p[i+2]=(byte)c;
    }
    static void digits(byte[] p,int x,int y,int t) {
        for(int j=-2;j<6;j++)for(int k=-1;k<16;k++)dot(p,x+k,y+j,0x252334);
        for(int d=3;d>=0;d--) {
            int mask=GLYPHS[t%10];
            for(int j=0;j<15;j++)if((mask&(1<<(14-j)))!=0)
                dot(p,x+d*4+j%3,y+j/3,0xeee9ff);
            t/=10;
        }
    }
    static void compass(byte[] p,int cx,int cy,int t) {
        for(int y=-7;y<=7;y++)for(int x=-7;x<=7;x++)
            if(x*x+y*y<=49)dot(p,cx+x,cy+y,x*x+y*y>=38?0x615f7f:0x353250);
        double angle=.16*t;
        for(int i=-3;i<=6;i++){
            int x=cx+(int)Math.round(i*StrictMath.sin(angle));
            int y=cy+(int)Math.round(i*StrictMath.cos(angle));
            dot(p,x,y,i<=0?0xa0a6c4:0xfff0ee);
        }
    }
    static void paint(byte[] image,int t,int mode,int seed) {
        // Compass and clock are independent of player yaw and control output.
        if(mode==1||mode==4)digits(image,3,4,(37*t+seed)%10000);
        if(mode==2||mode==4)compass(image,W-10,10,t+seed%29);
        if(mode==3||mode==4)for(int k=0;k<13;k++){
            int x=Math.floorMod(seed*17+k*31+t*(k%3+1),W);
            int y=Math.floorMod(seed*91+k*73+t*2,H);
            dot(image,x,y,0xf9f8ff);
            if(k%3==0)dot(image,x+1,y,0xdfdae7);
        }
    }

    /**
     * Independent controller instance. Only the frame, previous observation,
     * local tick clock and sealed gate and refresh weights are accessible.
     */
    static final class Adapter implements ShiroMotion.Source {
        final CoursePace drive;
        final Still veto;
        Adapter(CourseBrain.Net weights,Surface surface,int mode) {
            drive=new CoursePace(weights,()->surface.now,3);
            if(mode==0)veto=null;
            else if(mode==1)veto=Still.load();
            else if(mode==2)try(var source=StillCourse.class.getResourceAsStream("/shiro/fleck.bin")) {
                if(source==null)throw new IOException("missing test model");
                veto=new Still(new DataInputStream(new BufferedInputStream(source)));
            } catch(IOException e) { throw new UncheckedIOException(e); }
            else throw new IllegalArgumentException("controller mode");
        }
        @Override public void initialize() { drive.initialize(); }
        @Override public void clear() {
            drive.clear();
            if(veto!=null)veto.clear();
        }
        @Override public void observe(Controller.Lesson demo,int bits) {throw new AssertionError();}
        @Override public void useLesson(Controller.Lesson demo) {throw new AssertionError();}
        @Override public Controller.Decision next(net.minecraft.class_310 client) {
            var game=client.method_1522();
            if(game.field_1480!=W||game.field_1477!=H)return null;
            var motor=drive.brain;
            if(motor.pixels==null)motor.pixels=new GamePixels();
            try {
                byte[] image=motor.pixels.read(game.field_1476,game.method_30277(),W,H);
                // Invalid frames must stop immediately, before any redraw veto.
                boolean detail=false;
                for(int i=3;i<image.length;i+=3)if(image[i]!=image[0]||image[i+1]!=image[1]||image[i+2]!=image[2]){
                    detail=true;break;
                }
                if(!detail)return null;
                if(veto!=null&&motor.state.steps>0&&!veto.observed(image,motor.last))
                    return drive.predict(motor.last);
                return drive.predict(image);
            } finally { motor.pixels.erase(); }
        }
    }

    static final class Layers implements Observer {
        final Surface surface;
        final byte[] frame=new byte[W*H*3], previous=frame.clone();
        final int skin,seed;
        final DataOutputStream tape;
        int repeatTicks,repeatActions,overlayChange,painted,commands,running;
        boolean repeated,sameBefore;
        Layers(Surface surface,int seed,int skin,DataOutputStream tape) {
            this.surface=surface;this.skin=skin;this.seed=seed;this.tape=tape;
        }
        @Override public void before(int t,World w,byte[] rgb,float pitch,float yaw,boolean scheduled) {
            System.arraycopy(rgb,0,frame,0,frame.length);
            paint(frame,t,skin,seed);
            surface.upload(frame);
            repeated=!scheduled;
            sameBefore=t>1 && Arrays.equals(previous,frame);
            if(repeated) {
                repeatTicks++;
                if(!sameBefore)overlayChange++;
            }
            System.arraycopy(frame,0,previous,0,frame.length);
            if(tape!=null)try {
                tape.writeInt(t);
                tape.writeBoolean(scheduled);
                tape.writeDouble(w.x);
                tape.writeDouble(w.y);
                tape.writeDouble(w.z);
                tape.writeFloat(pitch);
                tape.writeFloat(yaw);
                tape.writeInt(w.gate);
                tape.writeBoolean(w.contact);
                tape.write(frame);
            } catch(IOException e) {throw new UncheckedIOException(e);}
            painted++;
        }
        @Override public void after(int t,int bits,float pitch,float yaw,boolean active) {
            boolean moved=bits!=0||pitch!=0||yaw!=0;
            check(!sameBefore||!moved,"action on identical texture");
            check(!moved||active,"emission while disarmed");
            if(moved)commands++;
            if(repeated&&moved)repeatActions++;
            if(active)running++;
            if(tape!=null)try {
                tape.writeInt(bits);
                tape.writeFloat(pitch);
                tape.writeFloat(yaw);
                tape.writeBoolean(active);
            } catch(IOException e) {throw new UncheckedIOException(e);}
        }
    }

    static void single(Surface surface,CourseBrain.Net weights,int seed,int skin,String stream,
                       int method,BufferedWriter rows,DataOutputStream tape)throws IOException {
        World w=new World(new Layout(seed),true);
        Layers visual=new Layers(surface,seed,skin,tape);
        Adapter brain=new Adapter(weights,surface,method);
        brain.initialize();
        Result result=drive(surface,w,brain,stream,seed,visual,null);
        brain.clear();
        check(visual.painted==result.t && visual.commands==result.commands,"observer mismatch");
        check(visual.running+result.disarmed==result.t,"activity accounting");
        rows.write(SKINS[skin]+","+visual.repeatTicks+","+visual.repeatActions+","+visual.overlayChange+",");
        rows.write(seed+",1,"+stream+","+METHODS[method]+",");
        result.write(rows);
    }
    static void run(String[] args, CourseBrain.Net model) {
        Path dir=Path.of(args[1]);
        int start=Integer.parseInt(args[2]),count=Integer.parseInt(args[3]);
        check(start>=1 && count>=1 && count<=128,"map range");
        try(var scene=new Surface();
            var out=Files.newBufferedWriter(dir.resolve("runs.csv"),StandardOpenOption.CREATE_NEW)) {
            out.write("overlay,held,held_motion,hud_changed,"+HEADER);
            if(args.length==4){
                for(int s=start;s<start+count;s++) {
                    for(int k=0;k<SKINS.length;k++)for(String stream:MODES)
                        for(int i=0;i<METHODS.length;i++)single(scene,model,s,k,stream,(i+s+k)%METHODS.length,out,null);
                    out.flush();
                }
            } else {
                check(count==1 && args.length==6,"recording arguments");
                int k=Integer.parseInt(args[4]);
                String stream=args[5];
                for(int i=0;i<METHODS.length;i++)try(var tape=new DataOutputStream(new BufferedOutputStream(
                        Files.newOutputStream(dir.resolve(METHODS[i]+".bin"),StandardOpenOption.CREATE_NEW)))){
                    single(scene,model,start,k,stream,i,out,tape);
                }
            }
        } catch(IOException e){throw new UncheckedIOException(e);}
    }

    public static void main(String[] args)throws IOException {
        var model=new CourseBrain.Net(Path.of(args[0]));
        constraints();
        Offscreen.exercise(()->run(args,model));
    }
}
