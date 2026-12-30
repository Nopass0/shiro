package dev.shiro.motion;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.concurrent.TimeUnit;

import static dev.shiro.motion.MotionCourse.*;
import static dev.shiro.motion.Trial.*;

/**
 * Hardware-independent integration test. A local process simulates collision,
 * gravity and drag, then round trips packet bodies using a separate decoder.
 * No game installation and no networking. Only this observer sees ground truth.
 */
public final class PrismCourse {
    static final String LOG = "seed,start,stream,policy,tick,scheduled,active,keys,pitch,yaw,dp,dy,"
            +"x,y,z,ground,collision,gates,leaps,mixed_leaps,blocked,valid\n";
    static final class Pipe implements AutoCloseable {
        final Process child;
        final BufferedReader reader;
        final PrintWriter writer;
        Pipe(Path root) throws IOException {
            child = new ProcessBuilder("node","--permission","--allow-fs-read="+root,
                    "world.cjs").directory(root.toFile()).redirectError(ProcessBuilder.Redirect.INHERIT).start();
            reader=child.inputReader(StandardCharsets.US_ASCII);
            writer=new PrintWriter(child.outputWriter(StandardCharsets.US_ASCII),true);
        }
        String query(String line) {
            try {
                writer.println(line);
                String v=reader.readLine();
                if(v==null || v.length()>512) throw new IOException("missing or invalid physics frame");
                return v;
            } catch(IOException err){throw new UncheckedIOException(err);}
        }
        public void close() throws IOException {
            writer.close();
            reader.close();
            try {
                if(!child.waitFor(10,TimeUnit.SECONDS)){
                    child.destroyForcibly(); throw new IOException("physics did not terminate");
                }
                if(child.exitValue()!=0)throw new IOException("physics failed "+child.exitValue());
            } catch(InterruptedException err) {
                child.destroyForcibly();
                Thread.currentThread().interrupt();
                throw new IOException(err);
            }
        }
    }

    /** Full stone barriers at z..z+1. Aperture width 3, height 3, sill 1. */
    static final class State extends World implements Observer {
        final Pipe pipe;
        final BufferedWriter log;
        final String label;
        final OutputStream video;
        float pitch, oldYaw, deltaPitch;
        int tick, bits, valid;
        boolean floor=true, fresh, active;
        State(Pipe pipe, Layout map, boolean rolling,BufferedWriter log,String label,OutputStream video){
            super(map,rolling);
            this.pipe=pipe; this.log=log;this.label=label;this.video=video;
            StringBuilder row=new StringBuilder("begin "+x+" "+vz);
            for(int i=0;i<GATES;i++){
                var g=map.gates[i];
                int gx=(int)Math.max(-2,Math.min(2,Math.round(g.x())));
                int gz=(int)Math.round(g.z());
                check(gx==g.x() && gz==g.z() && g.half()==1.5,"course alignment");
                row.append(" ").append(gx).append(" ").append(gz);
            }
            check(pipe.query(row.toString()).equals("ready"),"init physics");
        }
        @Override boolean grounded(){return floor;}
        @Override boolean solid(){return true;}

        // Ray enters the near face of a one-block slab. If inside the opening,
        // compare its first exit through the four inner walls to the far face.
        @Override int slabs(int c,double near,double eye,double dx,double up,double dz){
            boolean north=dz>=0;
            for(int n=0;n<GATES;n++){
                Gate gate=map.gates[north?n:GATES-1-n];
                double front=gate.z()-z,back=front+1,a,b;
                if(Math.abs(dz)<1e-10) {
                    if(front>0 || back<0)continue;
                    a=0;b=Double.POSITIVE_INFINITY;
                } else {
                    a=Math.max(0,(north?front:back)/dz);
                    b=(north?back:front)/dz;
                }
                if(b<=a)continue;
                if(a>=near || a>=29)break;
                double h=eye+a*up,r=x+a*dx-gate.x();
                if(h>=5)continue;
                if(h>=1 && h<=4 && Math.abs(r)<=1.5){
                    double side=dx==0?1e9:((dx<0?-1.5:1.5)-r)/dx;
                    double level=up==0?1e9:((up<0?1:4)-h)/up;
                    double d=Math.min(side,level);
                    if(a+d>=Math.min(near,b))continue;
                    if(d==level && up<0)return tile(0xee904d,r+d*dx,(a+d)*dz-front,1.06);
                    return tile(STONE[map.style],h+d*up,(a+d)*dz-front,.8);
                }
                if(Math.abs(r)>1.5 || h>4){
                    if(Math.abs(r)<1.72 && h<4.36)return rgb(0x17d7ce,frac(h*.91)<.20?.74:1.10);
                    return tile(STONE[map.style],r+.5*((int)(h*2)%2),h*2,1);
                }
                if(h>.87)return 0xffd677;
                if(Math.abs(r)<.37 && Math.abs(h+Math.abs(r)*.77-.48)<.12)return 0xffefb2;
                return tile(0xe14c43,r*2,h*3,1);
            }
            return c;
        }
        @Override public void before(int t,World w,byte[] rgb,float tilt,float yaw,boolean scheduled){
            tick=t; pitch=tilt; oldYaw=yaw; fresh=scheduled;
            if(video!=null)try{video.write(rgb);}catch(IOException err){throw new UncheckedIOException(err);}
        }
        @Override public void after(int t,int keys,float dp,float dy,boolean running) {
            check(t==tick,"tick order");bits=keys;deltaPitch=dp;active=running;
            check(active || (keys==0 && dp==0 && dy==0),"unsafe command after stop");
        }
        @Override void step(int keys,float yaw,float turn){
            check(keys==bits&&Math.abs(yaw-oldYaw-turn)<.0001,"unobserved turn");
            if(!fresh)check(bits==0&&turn==0&&deltaPitch==0,"stale movement");
            double lastZ=z;
            String[] step=pipe.query("tick "+tick+" "+keys+" "+yaw+" "+(pitch+deltaPitch)).split(" ");
            check(step.length==11 && Integer.parseInt(step[0])==tick,"bad player state");
            x=Double.parseDouble(step[1]);y=Double.parseDouble(step[2]);z=Double.parseDouble(step[3]);
            vx=Double.parseDouble(step[4]);vy=Double.parseDouble(step[5]);vz=Double.parseDouble(step[6]);
            boolean onGround=step[7].equals("1"), collision=step[8].equals("1");
            check(Math.abs(Double.parseDouble(step[9])-yaw)<.00025 &&
                  Math.abs(Double.parseDouble(step[10])-pitch-deltaPitch)<.00025,"packet angle");
            check(Double.isFinite(x+y+z+vx+vy+vz) && Math.abs(x)<=4.201 &&
                y>=-.0001 && y<=2.30 && Math.abs(z-lastZ)<=.8,"physics bounds");
            if(floor && !onGround && (keys&JUMP)!=0 && vy>0){
                leaps++;
                if((keys&FORWARD)!=0 && Math.abs(turn)>=.75)turningLeaps++;
            }
            floor=onGround;
            if(collision) {blocked++;if(!contact)hits++;}
            contact=collision;
            for(int i=0;i<GATES;i++){
                var g=map.gates[i];
                if(z>g.z()-.2999 && z<g.z()+1.2999) {
                    check(y>=.9999 && Math.abs(x-g.x())<=1.2001,"entered stone");
                }
            }
            // Count only after the trailing edge has crossed the back face.
            if(gate<GATES && z>=map.gates[gate].z()+1.30)gate++;
            valid++;
            try {
                log.write(label+tick+","+(fresh?1:0)+","+(active?1:0)+","+keys+","+pitch+","+oldYaw+
                    ","+deltaPitch+","+turn+","+x+","+y+","+z+","+(floor?1:0)+","+(contact?1:0)+","+
                    gate+","+leaps+","+turningLeaps+","+blocked+","+valid+"\n");
            }catch(IOException err){throw new UncheckedIOException(err);}
        }
        String audit() {
            String[] result=pipe.query("end").split(" ");
            int n=Integer.parseInt(result[0]), clicks=Integer.parseInt(result[1]);
            check(result.length==4 && n==valid && clicks>=0 && (clicks&1)==0 &&
                Integer.parseInt(result[2])==34*n+4*clicks && result[3].matches("[0-9a-f]{64}"),
                "truncated movement sequence");
            return String.join(",",result);
        }
    }

    static ShiroMotion.Source source(String mode,Surface camera,State state,CourseBrain.Net net) {
        return switch(mode) {
            case "drift" -> new DriftMotion.Capture(()->camera.now);
            case "gates" -> new CourseBrain(net,()->camera.now);
            case "pace" -> new CoursePace(net,()->camera.now,0);
            default -> baseline(mode,camera,state);
        };
    }
    static void batch(String[] args) {
        Path root=Path.of(args[0]),out=Path.of(args[1]);
        try(Pipe pipe=new Pipe(root);
            Surface camera=new Surface();
            var actions=Files.newBufferedWriter(out.resolve("trace.csv"),StandardOpenOption.CREATE_NEW);
            var results=Files.newBufferedWriter(out.resolve("runs.csv"),StandardOpenOption.CREATE_NEW);
            var packets=Files.newBufferedWriter(out.resolve("audit.csv"),StandardOpenOption.CREATE_NEW)){
            var net=new CourseBrain.Net(Path.of(args[2]));
            var adapter=args.length>3 ? new PrismMotor.Correction(Path.of(args[3])):null;
            results.write(HEADER);actions.write(LOG);
            packets.write("seed,start,stream,policy,frames,edges,bytes,sha256\n");
            for(String line:Files.readAllLines(out.resolve("jobs.txt"))){
                String[] p=line.split(" ");
                int seed=Integer.parseInt(p[0]),rolling=Integer.parseInt(p[1]);
                String rate=p[2], policy=p[3];
                String label=seed+","+rolling+","+rate+","+policy+",";
                boolean record=p.length==5 && p[4].equals("capture");
                try(OutputStream video=record?new BufferedOutputStream(Files.newOutputStream(
                    out.resolve("view.rgb"),StandardOpenOption.CREATE_NEW)):null) {
                    State stage=new State(pipe,new Layout(seed,true),rolling==1,actions,label,video);
                    if (record) {
                        // Observer-only geometry for drawing the replay after inference.
                        StringBuilder mapInfo=new StringBuilder("startX,finish,x1,z1,x2,z2,x3,z3\n")
                            .append(stage.x).append(',').append(stage.map.finish);
                        for(Gate g:stage.map.gates)mapInfo.append(',').append(g.x()).append(',').append(g.z());
                        Files.writeString(out.resolve("level.csv"),mapInfo.append('\n').toString(),
                            StandardOpenOption.CREATE_NEW);
                    }
                    ShiroMotion.Source motor;
                    if (policy.equals("teach")){
                        check(rate.equals("5"),"training cadence");
                        motor=new PrismLearn(net,()->camera.now,adapter,stage,seed,out.resolve("train.f32"));
                    }else if(policy.equals("learn") || policy.equals("press")) {
                        check(adapter!=null,"need trained head");
                        float blend=policy.equals("press")?0:1;
                        motor=new PrismMotor(net,()->camera.now,adapter,blend);
                    }else motor=source(policy,camera,stage,net);
                    motor.initialize();
                    Result r=drive(camera,stage,motor,rate,seed,stage,null);
                    motor.clear();
                    if(motor instanceof PrismLearn teacher)teacher.close();
                    check(r.t==stage.valid,"missing state");
                    if(!(motor instanceof Passive))check(r.stale==0,"reused movement");
                    packets.write(label+stage.audit()+"\n");
                    results.write(label);
                    r.write(results);
                    results.flush();
                }
            }
        } catch(IOException err) { throw new UncheckedIOException(err); }
    }
    public static void main(String[] args) {
        constraints();
        Offscreen.exercise(()->batch(args));
    }
}
