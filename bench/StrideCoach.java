package dev.shiro.motion;

import java.io.*;
import java.nio.file.*;
import java.util.SplittableRandom;
import static dev.shiro.motion.MotionCourse.*;
import static dev.shiro.motion.Trial.*;

/** Privileged aid for training only. No reference to this class in the test policy. */
public final class StrideCoach {
    static Controller.Decision teach(World world,float yaw,float pitchDelta,Stride net) {
        boolean target=world.gate<GATES;
        var gate=world.map.gates[Math.min(GATES-1,world.gate)];
        double width=gate.half()-RADIUS;
        double tx=gate.x()-world.x-1.6*world.vx;
        double dz=gate.z()-world.z-RADIUS;
        double z=Math.max(.60,dz-1.6*world.vz);
        double offset=tx-clip(tx,.64*width);
        double aim=target?Math.toDegrees(StrictMath.atan2(offset,z)):0;
        double delta=clip(clip(aim,31)-yaw,6),residual=aim-yaw-delta;
        double eta=(dz-1.5*world.vz)/(.285*net.density)+1.5;
        boolean jump=net.eligible && (!target || net.density<=.34 || eta<=8 || eta>=17);
        return new Controller.Decision(true,false,residual<-22,residual>22,jump,
            true,false,pitchDelta,(float)delta);
    }
    static void noise(byte[] rgb,int t,int stamp,int count) {
        for(int j=0;j<count;j++) {
            int x=Math.floorMod(stamp+37*j+t*(j%4+1),W);
            int y=Math.floorMod(stamp*73+j*39+t*3,H);
            StillCourse.dot(rgb,x,y,0xdadae4);
            if(j%3==1)StillCourse.dot(rgb,x+1,y,0xfdfdf2);
        }
        if((stamp&1)==1){
            int x=(stamp&2)==0?0:W-20;
            for(int i=0;i<20;i++)for(int j=0;j<10;j++)
                StillCourse.dot(rgb,x+i,j,(i+j+t)%6==0?0xefefe4:0x37485f);
        }
    }
    static void train(Path dest,CourseBrain.Net base,Stride.Net net,int first,int n) throws IOException {
        check(first>=16000&&n>0&&first+n<=19000,"training split");
        var rgb=new byte[W*H*3];
        long[] clock={0};
        var driver=new Stride(base,net,()->clock[0]);
        try(var out=new DataOutputStream(new BufferedOutputStream(
                Files.newOutputStream(dest,StandardOpenOption.CREATE_NEW)))) {
            for(int seed=first;seed<first+n;seed++) {
                var rng=new SplittableRandom(seed^0x30d8f031);
                int pattern=rng.nextInt(MIXED.length);
                int next=1,stamp=rng.nextInt(131072),count=rng.nextBoolean()?0:rng.nextInt(1,24);
                var world=new World(new Layout(seed),rng.nextBoolean());
                float pitch=world.map.pitch,yaw=world.map.yaw;
                driver.clear();
                int jump=0;
                boolean held=false;
                for(int t=1;t<TICKS&&!world.finished();t++) {
                    var d=RELEASE;
                    clock[0]=STEP*t;
                    if(t==next) {
                        next+=switch(seed%6) {
                            case 0,1 -> 2;
                            case 2 -> 4;
                            case 3 -> rng.nextInt(1,4);
                            default -> MIXED[pattern++%MIXED.length];
                        };
                        world.draw(rgb,W,H,pitch,yaw);
                        if(count>0)noise(rgb,t,stamp,count);
                        d=driver.suggest(rgb);
                        if(d==null)break;
                        if(driver.sparse) {
                            var teacher=teach(world,yaw,d.pitchDelta(),driver);
                            for(var v:driver.x)out.writeFloat(v);
                            out.writeFloat(teacher.yawDelta()/6f);
                            out.writeFloat(teacher.right()?1:teacher.left()?-1:0);
                            out.writeFloat(teacher.jump()?1:0);
                            if(net==null||rng.nextDouble()<.14)d=teacher;
                            if(rng.nextDouble()<(net==null?.09:.025)) {
                                int side=rng.nextInt(3);
                                d=new Controller.Decision(true,false,side==1,side==2,
                                    driver.eligible&&rng.nextBoolean(),true,false,d.pitchDelta(),
                                    (float)clip(d.yawDelta()+rng.nextDouble(-2.9,2.9),6));
                            }
                        }
                        driver.remember(d);
                    }
                    int mask=(d.forward()?FORWARD:0)|(d.left()?LEFT:0)|(d.right()?RIGHT:0)|
                            (d.sprint()?SPRINT:0);
                    if(d.jump()&&!held&&t-jump>=9&&world.grounded()) {held=true;jump=t;}
                    if(!d.jump())held=false;
                    if(held)mask|=JUMP;
                    yaw+=d.yawDelta();
                    pitch=(float)clip(pitch+d.pitchDelta(),90);
                    world.step(mask,yaw,d.yawDelta());
                }
            }
        }
    }
    public static void main(String[] args) throws IOException {
        train(Path.of(args[0]),new CourseBrain.Net(Path.of(args[1])),
            args[2].equals("-")?null:new Stride.Net(Path.of(args[2])),
            Integer.parseInt(args[3]),Integer.parseInt(args[4]));
    }
}
