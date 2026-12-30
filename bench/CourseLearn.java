package dev.shiro.motion;

import java.io.*;
import java.nio.file.*;
import java.util.SplittableRandom;

import static dev.shiro.motion.MotionCourse.*;
import static dev.shiro.motion.Trial.*;

/** Supervision is written only for procedural training maps. Never create labels for held maps. */
public final class CourseLearn {
    static int bits(Controller.Decision d) {
        return (d.forward()?FORWARD:0)|(d.left()?LEFT:0)|(d.right()?RIGHT:0)|
                (d.jump()?JUMP:0)|(d.sprint()?SPRINT:0);
    }

    static void train(Path dest,int first,int count,CourseBrain.Net model,int schedule) throws IOException {
        check(first>=10000 && count<2500 && first+count<=20000,"training split required");
        try(var out=new DataOutputStream(new BufferedOutputStream(
                Files.newOutputStream(dest,StandardOpenOption.CREATE_NEW)))) {
            byte[] rgb=new byte[W*H*3];
            var brain=new CourseBrain(model,()->0);
            var features=brain.state;
            for(int seed=first;seed<first+count;seed++) {
                var rng=new SplittableRandom(seed+1997L*schedule);
                int gap=seed%5==0?2:1;
                int next=1;
                int pattern=rng.nextInt(MIXED.length);
                boolean varied=seed%5==1;
                World w=new World(new Layout(seed),seed%2==0);
                float pitch=w.map.pitch,yaw=w.map.yaw;
                features.clear();
                int jump=0;
                boolean pressed=false;
                for(int t=1;t<TICKS&&!w.finished();t++) {
                    Controller.Decision d=RELEASE;
                    if(t==next) {
                        next+=varied?MIXED[pattern++%MIXED.length]:gap;
                        w.draw(rgb,W,H,pitch,yaw);
                        float[] input=features.see(rgb);
                        for(float v:input)out.writeFloat(v);
                        Controller.Decision guide=desired(w,pitch,yaw);
                        out.writeFloat(guide.yawDelta()/5);
                        out.writeFloat(guide.pitchDelta()/3);
                        out.writeFloat((guide.right()?1:0)-(guide.left()?1:0));
                        out.writeFloat(guide.jump()?1:0);
                        boolean learned=model!=null && rng.nextDouble()<(seed%4==0?1.0:.79);
                        d=learned?brain.decide(input):guide;
                        if(rng.nextDouble()<.13) {
                            int side=rng.nextInt(3);
                            d=new Controller.Decision(true,false,side==1,side==2,d.jump()&&rng.nextBoolean(),
                                true,false,d.pitchDelta()+(float)rng.nextDouble(-1,1),
                                d.yawDelta()+(float)rng.nextDouble(-2.8,2.8));
                        }
                        features.remember(d);
                    }
                    int mask=bits(d);
                    if(d.jump()&&!pressed&&t-jump>=9&&w.grounded()) {pressed=true;jump=t;}
                    if(!d.jump())pressed=false;
                    if(!pressed)mask&=~JUMP;
                    yaw+=d.yawDelta();
                    pitch=(float)clip(pitch+d.pitchDelta(),90);
                    w.step(mask,yaw,d.yawDelta());
                }
            }
        }
    }

    public static void main(String[] args) throws IOException {
        if(args[0].equals("train")) {
            var model=args[4].equals("-")?null:new CourseBrain.Net(Path.of(args[4]));
            train(Path.of(args[1]),Integer.parseInt(args[2]),Integer.parseInt(args[3]),model,
                    Integer.parseInt(args[5]));
            return;
        }
        var model=new CourseBrain.Net(Path.of(args[4]));
        String[] methods=args[0].equals("full")?
            new String[]{"still","run","periodic","teacher","timing","fresh","gates"}:
            new String[]{"gates"};
        constraints();
        Offscreen.exercise(()->batch(Path.of(args[1]),Integer.parseInt(args[2]),Integer.parseInt(args[3]),
                methods,(m,s,w)->m.equals("gates")?new CourseBrain(model,()->s.now):baseline(m,s,w)));
    }
}
