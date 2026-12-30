package dev.shiro.motion;

import java.io.*;
import java.nio.file.*;
import static dev.shiro.motion.MotionCourse.*;

/** Evaluation of the same controller on above-floor momentum and sparse updates. */
public final class CourseAdapt {
    static final String[] METHODS={"gates","steer","pulse","pace"};
    static ShiroMotion.Source agent(String method,Surface scene,CourseBrain.Net net) {
        return switch(method) {
            case "gates" -> new CourseBrain(net,()->scene.now);
            case "steer" -> new CoursePace(net,()->scene.now,1);
            case "pulse" -> new CoursePace(net,()->scene.now,2);
            case "pace" -> new CoursePace(net,()->scene.now,3);
            default -> throw new IllegalArgumentException(method);
        };
    }
    static void guard(CourseBrain.Net net) {
        byte[] rgb=new byte[W*H*3];
        World w=new World(new Layout(1000),false);
        w.draw(rgb,W,H,11,0);
        for(int mode=1;mode<=3;mode++) {
            long[] clock={STEP};
            var policy=new CoursePace(net,()->clock[0],mode);
            check(policy.predict(rgb)!=null,"initial frame");
            for(int j=1;j<=3;j++) {
                clock[0]+=STEP;
                check(policy.predict(rgb)==RELEASE,"repeat did not release");
            }
            clock[0]+=STEP;
            check(policy.predict(rgb)==null,"age cancellation");
            policy.clear();
            check(policy.request==0 && policy.history==0 && policy.brain.state.steps==0,"stale state");
            check(policy.predict(rgb)!=null,"restart");
            clock[0]+=205_000_000L;
            rgb[0]++;
            check(policy.predict(rgb)==null,"gap cancellation");
            policy.clear();
            check(policy.predict(new byte[W*H*3])==null,"empty capture");
            policy.clear();
        }
    }
    public static void main(String[] args) throws IOException {
        var model=new CourseBrain.Net(Path.of(args[0]));
        constraints();
        guard(model);
        String[] methods=args[4].equals("ablate")?METHODS:new String[]{"gates","pace"};
        Offscreen.exercise(()->batch(Path.of(args[1]),Integer.parseInt(args[2]),Integer.parseInt(args[3]),
                methods,(m,s,w)->agent(m,s,model)));
    }
}
