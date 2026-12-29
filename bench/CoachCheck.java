package dev.shiro.motion;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/** Compare the packaged controller tick by tick. No calls to a game. */
public final class CoachCheck {
    private static int bits(Controller.Decision d) {
        return (d.forward()?1:0)|(d.back()?2:0)|(d.left()?4:0)|(d.right()?8:0)|
            (d.jump()?16:0)|(d.sprint()?32:0)|(d.sneak()?64:0);
    }

    public static void main(String[] args) throws Exception {
        Controller c=Controller.load();
        byte[] frame=new byte[128*72*3];
        try (var in=new DataInputStream(new BufferedInputStream(Files.newInputStream(Path.of(args[0]))));
             var out=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(Path.of(args[1]))))) {
            int n=in.readInt();
            if (n<4 || n>1000) throw new IOException("segments");
            int ticks=Controller.Lesson.FRAMES;
            long[] teachTimes=new long[(n-2)*ticks], playTimes=teachTimes.clone(), update=teachTimes.clone();
            int at=0;
            for (int trial=0;trial<n;trial++){
                var demo=new Controller.Lesson();
                c.reset();
                for(int kind=0;kind<2;kind++){
                    if (kind==1) {
                        if (!demo.ready()) throw new AssertionError("lesson not ready");
                        c.reset();
                        for(int j=0;j<7;j++) if (c.adjustment(j)!=0) throw new AssertionError("leaked lesson");
                        c.useLesson(demo);
                        demo.erase();
                        for(int j=0;j<7;j++) out.writeFloat(c.adjustment(j));
                    }
                    for(int i=0;i<ticks;i++){
                        in.readFully(frame);
                        int label=kind==0 ? in.readUnsignedByte() : 0;
                        long start=System.nanoTime();
                        var result=c.tick(frame);
                        long forward=System.nanoTime();
                        if (kind==0) c.teach(demo,label);
                        long done=System.nanoTime();
                        if (trial>=2){
                            if (kind==0) {
                                teachTimes[at+i]=done-start;
                                update[at+i]=done-forward;
                            } else playTimes[at+i]=done-start;
                        }
                        if (kind==1) {
                            out.writeInt(bits(result));
                            out.writeFloat(result.pitchDelta());
                            out.writeFloat(result.yawDelta());
                        }
                    }
                }
                if (trial>=2) at+=ticks;
            }
            if (in.read()!=-1) throw new IOException("trailing data");
            if (at!=teachTimes.length) throw new AssertionError("wrong counts");
            for (long[] values:new long[][]{teachTimes,playTimes,update}) {
                Arrays.sort(values);
                for(int p:new int[]{50,95,99,100}) out.writeLong(values[(values.length-1)*p/100]);
            }
        }
    }
}
