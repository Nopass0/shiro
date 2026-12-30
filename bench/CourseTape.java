package dev.shiro.motion;

import java.io.*;
import java.nio.file.*;
import static dev.shiro.motion.MotionCourse.*;

/** Observer-only replay from sealed physics, gated inputs and controller weights. */
public final class CourseTape implements Observer {
    static final int WIDTH=448, HEIGHT=252;
    final byte[] picture=new byte[WIDTH*HEIGHT*3];
    final DataOutputStream out;
    boolean updated;
    CourseTape(DataOutputStream out) { this.out=out; }

    @Override public void before(int t, World w, byte[] rgb,float pitch,float yaw,boolean scheduled) {
        try {
            out.writeInt(t);
            out.writeDouble(w.x);
            out.writeDouble(w.y);
            out.writeDouble(w.z);
            out.writeFloat(pitch);
            out.writeFloat(yaw);
            out.writeInt(w.gate);
            out.writeBoolean(w.contact);
            out.writeBoolean(scheduled);
            // Inspector image. The network only sees the small image actually
            // uploaded, including repeats, and never receives this rerender.
            w.draw(picture,WIDTH,HEIGHT,pitch,yaw);
            out.write(picture);
            out.write(rgb);
            updated=true;
        } catch(IOException e) { throw new UncheckedIOException(e); }
    }
    @Override public void after(int t,int keys,float pitch,float yaw,boolean active) {
        try {
            check(updated,"unmatched command");
            updated=false;
            out.writeInt(keys);
            out.writeFloat(pitch);
            out.writeFloat(yaw);
            out.writeBoolean(active);
        } catch(IOException e) { throw new UncheckedIOException(e); }
    }

    static void record(String[] args) {
        int seed=Integer.parseInt(args[2]),rolling=Integer.parseInt(args[3]);
        String stream=args[4],policy=args[5];
        try(Surface surface=new Surface();
            var trace=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(
                Path.of(args[1],"motion.bin"),StandardOpenOption.CREATE_NEW)));
            var row=Files.newBufferedWriter(Path.of(args[1],"runs.csv"),StandardOpenOption.CREATE_NEW)) {
            Layout map=new Layout(seed);
            World world=new World(map,rolling==1);
            ShiroMotion.Source brain=policy.equals("gates")?
                    new CourseBrain(new CourseBrain.Net(Path.of(args[0])),()->surface.now):
                    baseline(policy,surface,world);
            brain.initialize();
            trace.writeDouble(map.finish);
            for(Gate g:map.gates) {
                trace.writeDouble(g.x());
                trace.writeDouble(g.z());
                trace.writeDouble(g.half());
            }
            Result result=drive(surface,world,brain,stream,seed,new CourseTape(trace),null);
            brain.clear();
            row.write(HEADER);
            row.write(seed+","+rolling+","+stream+","+policy+",");
            result.write(row);
        } catch(IOException e) {throw new UncheckedIOException(e);}
    }

    public static void main(String[] args) {
        constraints();
        Offscreen.exercise(()->record(args));
    }
}
