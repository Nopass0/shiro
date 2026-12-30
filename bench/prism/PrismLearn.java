package dev.shiro.motion;

import java.io.*;
import java.nio.file.*;
import java.util.SplittableRandom;
import java.util.function.LongSupplier;
import static dev.shiro.motion.MotionCourse.*;

/** Map state is available only when producing labels on the separate training range. */
final class PrismLearn extends PrismMotor implements AutoCloseable {
    final PrismCourse.State world;
    final SplittableRandom random;
    final DataOutputStream out;
    final float guide;

    PrismLearn(CourseBrain.Net net,LongSupplier clock,Correction model,PrismCourse.State world,
               int seed,Path path) throws IOException {
        super(net,clock,model,1);
        check(seed>=801000 && seed<802000,"training map only");
        this.world=world;
        random=new SplittableRandom(152417L*seed);
        out=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(path,
            StandardOpenOption.CREATE, StandardOpenOption.APPEND)));
        guide=seed%6==0 ? 0 : model==null?.74f:.19f;
    }

    Controller.Decision apply(Controller.Decision d,int gap){
        if(gap<4)return d;
        int i=world.gate;
        if(i<GATES && world.z>world.map.gates[i].z()+.1)i++;
        Gate g=world.map.gates[Math.min(GATES-1,i)];
        boolean done=i>=GATES;
        double distance=g.z()+.55-world.z;
        double offset=g.x()-world.x;
        if(done)offset*=.18;
        double carried=world.vx*(world.grounded()?1.5:4.4);
        double delta=offset-carried;
        double current=world.oldYaw;
        double target=clip(Math.toDegrees(Math.atan2(delta,Math.max(1.45,distance))),34);
        double strafe=delta-.55*Math.sin(Math.toRadians(current));
        double turn=clip((target-current)*.93,10);
        double effort=Math.abs(strafe)/(Math.max(distance*.16,.40));
        float side=done || effort<1?0:strafe<0?-1:1;
        try {
            for(float value:input)out.writeFloat(value);
            out.writeFloat((float)turn/10);out.writeFloat(side);
        }catch(IOException err){throw new UncheckedIOException(err);}
        if(random.nextDouble()>=guide)return super.apply(d,gap);
        if(random.nextDouble()<.08)side=random.nextInt(3)-1;
        return steer(d,(float)(turn+random.nextDouble(-1,1)),side);
    }

    public void close() throws IOException{out.close();}
}
