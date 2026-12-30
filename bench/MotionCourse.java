package dev.shiro.motion;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.file.*;
import java.util.*;
import net.minecraft.class_1041;
import net.minecraft.class_276;
import net.minecraft.class_310;
import static org.lwjgl.opengl.GL30.*;
import static dev.shiro.motion.Trial.*;

/**
 * Closed-loop ground course for the packaged motor policies. No real game, input
 * device, external world or screen access. Only the privileged teacher receives a
 * World in this benchmark. RGB policies receive the same rendered texture, but at
 * the position reached by their own keys, impulses and camera commands.
 */
public final class MotionCourse {
    static final int W=128,H=72,TICKS=160, GATES=3;
    static final double RADIUS=.24, HALF=4.50, BAR=.78, EYES=1.62;
    static final long STEP=50_000_000L;
    static final int EVENT=57;
    static final Controller.Decision RELEASE=FreshMotion.Capture.RELEASE;
    static final int[] MIXED={1,2,1,4,1,3,1,1,2,2,3,1,2,1,4};
    static final String[] POLICY={"still","run","periodic","teacher","timing","fresh"};
    static final String[] STREAM={"20","10","5","mixed","drop","frozen","focus","mouse","blank","clock"};
    static final int[] GROUND={0x82a761,0x87967a,0x92827b,0x7c9066};
    static final int[] WALL={0xcc8057,0xa17b70,0x925a55,0xb48264};
    static final int[] STONE={0x7e5362,0x59657d,0x896752,0x65566e};

    static void check(boolean ok,String msg) { if(!ok) throw new AssertionError(msg); }
    static double sq(double x){ return x*x; }
    static double clip(double a,double max) { return Math.max(-max,Math.min(max,a)); }
    static double frac(double x) { return x-Math.floor(x); }
    static int rgb(int c,double light) {
        return Math.min(255,(int)((c>>16)*light))<<16 |
            Math.min(255,(int)(((c>>8)&255)*light))<<8 | Math.min(255,(int)((c&255)*light));
    }
    static int tile(int c,double x,double y,double light) {
        int k=((int)Math.floor(x)*876569^(int)Math.floor(y)*1931347)*1574903;
        double shade=(frac(x)<.047 || frac(y)<.052) ? .75: .88+(k>>>24)*.001;
        return rgb(c,light*shade);
    }

    record Gate(double x,double z,double half) {}
    static final class Layout {
        final Gate[] gates=new Gate[GATES];
        final int style;
        final double startX, finish, traction, focus;
        final float pitch, yaw;
        Layout(int seed) {
            var rng=new SplittableRandom(seed);
            boolean transfer=seed>=90000;
            style=rng.nextInt(4);
            focus=transfer?rng.nextDouble(.88,1.18):1;
            startX=rng.nextDouble(-.65,.65);
            pitch=(float)rng.nextDouble(7.5,13.5);
            yaw=(float)rng.nextDouble(-4.5,4.5);
            traction=rng.nextDouble(.93,1.07);
            double z=0;
            int side=rng.nextBoolean()?1:-1;
            for(int i=0;i<GATES;i++) {
                if(i>0 && rng.nextDouble()<.82) side*=-1;
                z+=transfer?rng.nextDouble(5.5,7.35):rng.nextDouble(5.75,7.1);
                gates[i]=transfer?new Gate(side*rng.nextDouble(.40,2.55),z,rng.nextDouble(1.06,1.48)):
                        new Gate(side*rng.nextDouble(.76,2.42),z,rng.nextDouble(1.22,1.70));
                check(Math.abs(gates[i].x)+gates[i].half<HALF,"gates inside corridor");
            }
            finish=z+1.15;
        }
    }

    static final class World {
        final Layout map;
        double x,y,z,vx,vy,vz;
        int gate,hits,blocked,leaps,turningLeaps;
        boolean contact;
        World(Layout layout,boolean rolling) {
            map=layout;x=layout.startX;
            vz=rolling?.18:0;
        }
        boolean grounded() { return y==0; }
        void step(int keys,float yaw,float turn) {
            double forward=((keys&FORWARD)!=0?1:0)-((keys&BACK)!=0?1:0);
            double right=((keys&RIGHT)!=0?1:0)-((keys&LEFT)!=0?1:0);
            double a=Math.toRadians(yaw);
            double co=StrictMath.cos(a),si=StrictMath.sin(a);
            double speed=((keys&SPRINT)!=0?.285:(keys&SNEAK)!=0?.105:.220)*map.traction;
            double len=Math.max(1,Math.sqrt(sq(forward)+sq(right)));
            double drag=grounded()?.41:.76;
            vx=drag*vx+(1-drag)*speed*(si*forward+co*right)/len;
            vz=drag*vz+(1-drag)*speed*(co*forward-si*right)/len;
            if(grounded() && (keys&JUMP)!=0) {
                leaps++;
                if((keys&FORWARD)!=0 && Math.abs(turn)>=.75) turningLeaps++;
                vy=.414;
            }
            y=Math.max(0,y+vy);
            vy=grounded()?0:vy-.078;
            x+=vx;
            if(Math.abs(x)>HALF-RADIUS) {x=clip(x,HALF-RADIUS);vx=0;}
            // A cleared checkpoint closes behind the body. Crossing is measured
            // at the front of a circular player, gates have zero thickness.
            double next=z+vz, back=gate==0?0:map.gates[gate-1].z-RADIUS;
            if(next<back) {next=back;vz=0;}
            boolean stuck=false;
            if(gate<GATES) {
                Gate g=map.gates[gate];
                if(next+RADIUS>=g.z) {
                    double alpha=(g.z-RADIUS-z)/Math.max(.000001,next-z);
                    double cross=x-(1-alpha)*vx;
                    if(Math.abs(cross-g.x)+RADIUS<=g.half && y>=BAR) gate++;
                    else {
                        if(!contact) hits++;
                        blocked++;
                        stuck=true;
                        next=g.z-RADIUS-.0001;
                        vz=0;
                    }
                }
            }
            z=next;
            contact=stuck;
            check(Double.isFinite(x+y+z)&&x>=-HALF&&x<=HALF&&z>=0,"invalid physics");
        }
        boolean finished(){return gate==GATES&&z>=map.finish;}

        /** Top-down RGB. No HUD, state channel, text or injected movement. */
        void draw(byte[] pixels,int width,int height,float pitch,float yaw) {
            int index=0;
            double a=Math.toRadians(yaw),b=Math.toRadians(pitch);
            double cy=StrictMath.cos(a),sy=StrictMath.sin(a),cp=StrictMath.cos(b),sp=StrictMath.sin(b);
            double eye=y+EYES;
            int style=map.style;
            for(int py=0;py<height;py++) {
                double dy=(height*.5-py-.5)/(width*.5*map.focus);
                double up=dy*cp-sp, f=cp+dy*sp;
                double floor=up<0 ? -eye/up:1000;
                for(int px=0;px<width;px++) {
                    double right=(px+.5-width*.5)/(width*.5*map.focus);
                    double dx=right*cy+f*sy,dz=f*cy-right*sy;
                    double side=dx>0?1:-1;
                    double wall=(HALF-side*x)/Math.max(.000001,Math.abs(dx));
                    int c;
                    double near=Math.min(wall,floor);
                    if(wall<floor && wall<32 && eye+wall*up<5) {
                        double ry=eye+wall*up,rz=z+wall*dz;
                        boolean base=ry<.68 || ry>4.55;
                        c=tile(base?STONE[style]:WALL[style],rz*1.07+((int)(ry*2)%2)*.5,
                                ry*2,dx>0?1.08:.86);
                        if(frac((rz+.6)/4.5)<.07)c=rgb(0x75575b,ry>1.8&&ry<2.3?2.1:.89);
                    } else if(floor<wall&&floor<32) {
                        double rx=x+floor*dx, rz=z+floor*dz;
                        c=tile(Math.abs(rx)>HALF-.55?0xdac491:GROUND[style],
                            rx*1.5+.5*((int)Math.floor(1.5*rz)&1),rz*1.5,
                            frac((rz+.42*rx)/3.9)<.19?.82:1.05);
                        if(rz>map.finish-.20 && rz<map.finish+.20)
                            c=(((int)Math.floor(rx*4)&1)==0)?0xffffef:0x26344a;
                    } else {
                        c=rgb(0x87bcd5,Math.max(.72,1.15-.34*up));
                    }
                    if(dz>.001)for(int j=gate;j<GATES;j++) {
                        Gate g=map.gates[j];
                        double dist=(g.z-z)/dz;
                        if(dist>near || dist>29)break;
                        double h=eye+dist*up;
                        if(h>4.6) continue;
                        double r=x+dist*dx-g.x;
                        double inset=g.half-Math.abs(r);
                        if(inset>=0 && h>=BAR && h<4.15)continue;
                        if(inset<0 || h>=4.15) {
                            c=tile(STONE[style],r+.5*((int)(h*2)%2),h*2,1);
                            if(inset>-.22 && h<4.36)c=rgb(0x17d7ce,frac(h*.91)<.20?.74:1.10);
                        } else {
                            c=h>BAR-.13?0xffd677:tile(0xe14c43,r*2,h*3,1);
                            if(Math.abs(r)<.37 && Math.abs(h+Math.abs(r)*.77-.48)<.12)c=0xffefb2;
                        }
                        break;
                    }
                    pixels[index++]=(byte)(c>>16);
                    pixels[index++]=(byte)(c>>8);
                    pixels[index++]=(byte)c;
                }
            }
        }
    }

    static Controller.Decision desired(World world,float pitch,float yaw) {
        boolean target=world.gate<GATES;
        Gate g=world.map.gates[Math.min(world.gate,GATES-1)];
        double gap=g.z-world.z;
        double error=g.x-world.x;
        double look=target?clip(Math.toDegrees(StrictMath.atan2(error,Math.max(1.8,gap))),22):0;
        double lead=error-1.6*world.vx;
        int side=target&&Math.abs(lead)>.40?(lead>0?1:-1):0;
        boolean leap=target && world.grounded() && gap<Math.max(.35,world.vz*5.8) &&
            Math.abs(error)<g.half+.28;
        return new Controller.Decision(true,false,side<0,side>0,leap,true,false,
                (float)clip((11.5-pitch)*.65,3),(float)clip((look-yaw)*.66,5));
    }

    static class Passive implements ShiroMotion.Source {
        @Override public void initialize() {}
        @Override public void clear() {}
        @Override public void observe(Controller.Lesson d,int m) {throw new AssertionError();}
        @Override public void useLesson(Controller.Lesson d) {throw new AssertionError();}
        @Override public Controller.Decision next(class_310 c) {return RELEASE;}
    }
    static final class Constant extends Passive {
        int ticks;
        final boolean jump;
        Constant(boolean jump){this.jump=jump;}
        @Override public void clear(){ticks=0;}
        @Override public Controller.Decision next(class_310 c) {
            return new Controller.Decision(true,false,false,false,jump&&++ticks%12==0,true,false,0,0);
        }
    }
    static final class Teacher extends Passive {
        final World world;
        final Bridge.Player player;
        Teacher(World w, Bridge.Player p) {world=w;player=p;}
        @Override public Controller.Decision next(class_310 c) {
            return desired(world,player.pitch,player.yaw);
        }
    }

    /** Explicitly dropped captures yield no command. Tick checks still execute. */
    static final class Sensor extends Passive {
        final ShiroMotion.Source input;
        boolean drop;
        Sensor(ShiroMotion.Source input){this.input=input;}
        @Override public void initialize(){input.initialize();}
        @Override public void clear(){input.clear();}
        @Override public Controller.Decision next(class_310 c){return drop?RELEASE:input.next(c);}
    }

    static final class Surface extends Bridge.Game implements AutoCloseable {
        final int texture=glGenTextures(),fb=glGenFramebuffers();
        final Offscreen.Client surface=new Offscreen.Client(fb,texture,W,H);
        final ByteBuffer rgba=ByteBuffer.allocateDirect(W*H*4);
        Surface() {
            glBindTexture(GL_TEXTURE_2D,texture);
            glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,W,H,0,GL_RGBA,GL_UNSIGNED_BYTE,0L);
            glBindFramebuffer(GL_FRAMEBUFFER,fb);
            glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,texture,0);
            check(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE,"incomplete target");
            glBindFramebuffer(GL_FRAMEBUFFER,0);
        }
        @Override public class_1041 method_22683() { return surface.window; }
        @Override public class_276 method_1522() { return surface.game; }
        void upload(byte[] data) {
            rgba.clear();
            for(int y=H-1;y>=0;y--) {
                int p=W*3*y;
                for(int x=0;x<W;x++)
                    rgba.put(data[p++]).put(data[p++]).put(data[p++]).put((byte)255);
            }
            glBindTexture(GL_TEXTURE_2D,texture);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,W,H,GL_RGBA,GL_UNSIGNED_BYTE,rgba.flip());
            glFinish();
            check(glGetError()==GL_NO_ERROR,"upload");
        }
        @Override public void close() {
            glDeleteFramebuffers(fb);
            glDeleteTextures(texture);
        }
    }

    static final class Result {
        int t,finish,gate,hits,blocked,leaps,turningLeaps,triples,commands,duplicate,stale,drop;
        int before,after,stop,disarmed,forward,jump,first,postFrozen;
        double ratio;
        void write(BufferedWriter log) throws IOException {
            log.write(t+","+finish+","+gate+","+hits+","+blocked+","+leaps+","+turningLeaps+","+
                triples+","+commands+","+duplicate+","+stale+","+drop+","+before+","+after+","+
                stop+","+disarmed+","+ratio+","+forward+","+jump+","+first+","+postFrozen+"\n");
        }
    }
    // Observer receives all states for external inspection, never delegates to the policy.
    interface Observer {
        void before(int t,World w,byte[] rgb,float pitch,float yaw,boolean scheduled);
        void after(int t,int bits,float tilt,float turn,boolean active);
    }
    static final String HEADER="seed,start,stream,policy,ticks,finish,gates,contacts,blocked,leaps,"+
        "turning_leaps,triples,actions,equal,equal_actions,dropped,before,after,stop,disarmed,progress,forward,jump,first,post_frozen\n";

    static boolean fault(String stream) {
        return switch(stream) {
            case "frozen","focus","mouse","blank","clock" -> true;
            default -> false;
        };
    }

    static Result drive(Surface scene,World w,ShiroMotion.Source source,String stream,int seed,
                        Observer observer,DataOutputStream latency) throws IOException {
        Result r=new Result();
        Sensor input=new Sensor(source);
        ShiroMotion agent=new ShiroMotion(input,(c,k)->((Bridge.Key)k).physical,()->scene.now);
        scene.focus=true;
        scene.mouse.x=10;
        scene.player.yaw=w.map.yaw;
        scene.player.pitch=w.map.pitch;
        scene.player.ground=true;
        scene.now=1;
        scene.toggle.push();
        agent.start(scene,scene.toggle,scene.options.demo);
        agent.end(scene,scene.toggle);
        scene.toggle.down=false;
        check(agent.active()&&scene.options.down()==0,"arm");
        byte[] rgb=new byte[W*H*3],prior=new byte[rgb.length];
        boolean reading=source instanceof ShiroMotion.Local||source instanceof FreshMotion.Capture||
                !(source instanceof Passive) || observer!=null;
        int index=Math.floorMod(seed,MIXED.length), next=1;
        boolean interrupted=false;
        for(int t=1;t<=TICKS;t++) {
            boolean event=t==EVENT;
            boolean frozen=stream.equals("frozen") && t>=EVENT && t<EVENT+10;
            boolean scheduled=t==next&&!frozen;
            if(t==next) next+=switch(stream) {
                case "10" -> 2;
                case "5" -> 4;
                case "mixed","drop" -> MIXED[index++%MIXED.length];
                default -> 1;
            };
            input.drop=stream.equals("drop")&&!scheduled;
            if(input.drop)r.drop++;
            scene.player.ground=w.grounded();
            if(scheduled&&reading) {
                w.draw(rgb,W,H,scene.player.pitch,scene.player.yaw);
                if(event&&stream.equals("blank"))Arrays.fill(rgb,(byte)0);
                scene.upload(rgb);
            }
            if(event) {
                if(stream.equals("focus"))scene.focus=false;
                if(stream.equals("mouse"))scene.mouse.x+=1;
            } else scene.focus=true;
            boolean repeated=reading && t>1 && !input.drop && Arrays.equals(prior,rgb);
            if(!input.drop && reading)System.arraycopy(rgb,0,prior,0,rgb.length);
            if(observer!=null)observer.before(t,w,rgb,scene.player.pitch,scene.player.yaw,scheduled);
            float pitch=scene.player.pitch,yaw=scene.player.yaw;
            scene.now+=event&&stream.equals("clock")?400_000_000L:STEP;
            boolean active=agent.active();
            long start=System.nanoTime();
            agent.start(scene,scene.toggle,scene.options.demo);
            int bits=scene.options.down();
            pitch=scene.player.pitch-pitch;
            yaw=scene.player.yaw-yaw;
            agent.end(scene,scene.toggle);
            long nanos=System.nanoTime()-start;
            if(active && t<TICKS && latency!=null) {
                latency.writeByte(input.drop?2:repeated?1:0);
                latency.writeLong(nanos);
            }
            check(scene.options.down()==0,"key after end");
            check((bits&3)!=3&&(bits&12)!=12&&Math.abs(pitch)<9.01&&Math.abs(yaw)<14.01,"invalid motion");
            boolean moved=bits!=0||pitch!=0||yaw!=0;
            if(interrupted)check(!agent.active()&&!moved,"movement after cancellation");
            if(input.drop)check(!moved,"input on dropped callback");
            if(!agent.active()&&active)r.stop=t;
            if(!agent.active()) {
                interrupted=true;
                r.disarmed++;
            }
            if(moved) {
                if(r.first==0)r.first=t;
                if((bits&FORWARD)!=0)r.forward++;
                if((bits&JUMP)!=0)r.jump++;
                if(t>=EVENT+3)r.postFrozen++;
                r.commands++;
                if((bits&17)==17&&Math.abs(yaw)>=.75)r.triples++;
                if(t<EVENT)r.before++;
                else r.after++;
            }
            if(repeated && active && t<TICKS) {
                r.duplicate++;
                if(moved)r.stale++;
            }
            if(observer!=null)observer.after(t,bits,pitch,yaw,agent.active());
            w.step(bits,scene.player.yaw,yaw);
            if(r.finish==0 && w.finished())r.finish=t;
            r.t=t;
            if(!fault(stream) && (r.finish!=0||interrupted)) break;
            if(fault(stream) && t==EVENT+19)break;
        }
        if(agent.active()) {
            scene.mouse.x++;
            scene.now+=STEP;
            agent.start(scene,scene.toggle,scene.options.demo);
            agent.end(scene,scene.toggle);
        }
        check(!agent.active()&&scene.options.down()==0,"stop");
        r.gate=w.gate;
        r.hits=w.hits;
        r.leaps=w.leaps;
        r.turningLeaps=w.turningLeaps;
        r.blocked=w.blocked;
        r.ratio=Math.min(1,w.z/w.map.finish);
        return r;
    }
    static ShiroMotion.Source baseline(String method,Surface scene,World world){
        return switch(method) {
            case "still" -> new Passive();
            case "run" -> new Constant(false);
            case "periodic" -> new Constant(true);
            case "teacher" -> new Teacher(world,scene.player);
            case "timing" -> new ShiroMotion.Local();
            case "fresh" -> new FreshMotion.Capture(()->scene.now);
            default -> throw new IllegalArgumentException(method);
        };
    }
    interface Factory {
        ShiroMotion.Source create(String method,Surface scene,World world);
    }
    static void batch(Path out,int first,int count,String[] methods,Factory factory) {
        try(Surface scene=new Surface();
            BufferedWriter log=Files.newBufferedWriter(out.resolve("runs.csv"),StandardOpenOption.CREATE_NEW)) {
            log.write(HEADER);
            Map<String,DataOutputStream> times=new HashMap<>();
            try {
                for(int seed=first;seed<first+count;seed++) {
                    Layout layout=new Layout(seed);
                    for(int a=0;a<2;a++)for(String stream: STREAM) {
                        boolean fault=fault(stream);
                        if(fault && a==0) continue;
                        for(int p=0;p<methods.length;p++) {
                            String method=methods[(p+seed+a)%methods.length];
                            boolean control=List.of("still","run","periodic","teacher").contains(method);
                            if(control && (fault || !(stream.equals("20")||stream.equals("drop")))) continue;
                            World world=new World(layout,a==1);
                            ShiroMotion.Source source=factory.create(method,scene,world);
                            source.initialize();
                            String channel=method+"-"+stream;
                            if(!times.containsKey(channel))
                                times.put(channel,new DataOutputStream(new BufferedOutputStream(
                                        Files.newOutputStream(out.resolve(channel+".bin"),StandardOpenOption.CREATE_NEW))));
                            Result r=drive(scene,world,source,stream,seed,null,times.get(channel));
                            source.clear();
                            log.write(seed+","+a+","+stream+","+method+",");
                            r.write(log);
                        }
                    }
                    log.flush();
                }
            } finally {for(var f:times.values())f.close();}
        } catch(IOException e) {throw new UncheckedIOException(e);}
    }

    static void constraints() {
        Layout map=new Layout(1000);
        World stopped=new World(map,false);
        for(int t=0;t<200;t++)stopped.step(0,0,0);
        check(stopped.x==map.startX && stopped.y==0 && stopped.z==0,"unforced motion");
        World moving=new World(map,true);
        for(int t=0;t<200;t++)moving.step(0,0,0);
        check(moving.z>0 && moving.z<.16,"unforced rolling");
        for(boolean centered:new boolean[]{true,false}) {
            World w=new World(map,false);
            w.x=centered?map.gates[0].x:Math.copySign(HALF-RADIUS,-map.gates[0].x);
            for(int t=0;t<60;t++)w.step(FORWARD,0,0);
            check(w.gate==0 && w.blocked>20 && w.z<map.gates[0].z-RADIUS,"bar hit");
            for(int t=0;t<10;t++)w.step(FORWARD|(t==0?JUMP:0),0,0);
            check(w.leaps==1 && w.gate==(centered?1:0),"gate positioning");
        }
        World a=new World(map,false), b=new World(map,false);
        byte[] one=new byte[W*H*3],two=new byte[W*H*3];
        a.draw(one,W,H,10,0);
        b.draw(two,W,H,10,0);
        check(Arrays.equals(one,two),"renderer is nondeterministic");
        a.step(FORWARD,0,0);
        a.draw(one,W,H,10,0);
        check(!Arrays.equals(one,two),"keys not connected to camera");
        a.draw(two,W,H,10,3);
        check(!Arrays.equals(one,two),"turn not connected to camera");
        a.draw(two,W,H,13,0);
        check(!Arrays.equals(one,two),"pitch not connected to camera");
    }

    public static void main(String[] args) {
        constraints();
        Offscreen.exercise(()->batch(Path.of(args[0]),Integer.parseInt(args[1]),Integer.parseInt(args[2]),
                POLICY,MotionCourse::baseline));
    }
}
