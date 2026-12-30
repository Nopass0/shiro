package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;
import static dev.shiro.motion.PulseReplay.N;
import static org.lwjgl.opengl.GL30.*;

/** A fifth RGB source uses the same GL texture. Alternate its order each trial. */
public final class TakeoffReplay {
    private static Trial.View view(Trial guard, float pitch, float yaw) {
        return new Trial.View(guard,guard,guard,Trial.Status.READY,true,pitch,yaw,0,0);
    }

    static void replay(byte[][] images,int window,int mode,FreshReplay.Surface scene,
                       TakeoffMotion.Capture model,DataOutputStream out) throws IOException {
        var guard=new Trial();
        float pitch=0,yaw=0;
        if(guard.arm(view(guard,pitch,yaw),0)!=Trial.Status.READY) throw new AssertionError("arm");
        int next=0,cycle=window*7;
        int[] schedule=PulseReplay.SCHEDULES[mode];
        boolean active=true;
        for(int t=0;t<N;t++){
            scene.at=t*FreshReplay.TICK;
            if(t==next){
                scene.upload(images[t]);
                next+=schedule[cycle++%schedule.length];
            }
            int nanos=0,mask=0;
            var proposal=TakeoffMotion.Capture.RELEASE;
            if(active){
                long start=System.nanoTime();
                var d=model.next(scene.client);
                nanos=Math.toIntExact(System.nanoTime()-start);
                if(d==null){
                    active=false;
                    model.clear();
                } else {
                    proposal=d;
                    var order=guard.commit(view(guard,pitch,yaw),d,scene.at+40_000_000L);
                    pitch=order.pitch();yaw=order.yaw(); mask=order.keys();
                }
            }
            out.writeBoolean(active);
            PulseReplay.write(out,proposal);
            out.writeByte(mask);
            out.writeInt(nanos);
        }
        model.clear();
        if(!model.cleared()||glGetError()!=GL_NO_ERROR) throw new AssertionError("cleanup");
    }

    public static void main(String[] args) {
        if(args.length!=2) throw new IllegalArgumentException("frames output");
        int count=Integer.parseInt(args[0]);
        if(count<N||count>20000) throw new IllegalArgumentException("length");
        Offscreen.exercise(()->{
            byte[][] rgb=new byte[N][PulseReplay.LEN];
            try(var in=new DataInputStream(new BufferedInputStream(System.in));
                var out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(args[1])));
                var scene=new FreshReplay.Surface()){
                var pulse=new PulseMotion.Capture(()->scene.at);
                var impulse=new ImpulseMotion.Capture(()->scene.at);
                var policy=new TakeoffMotion.Capture(()->scene.at);
                pulse.initialize(); impulse.initialize(); policy.initialize();
                for(int i=0;i<count/N;i++){
                    for(byte[] frame:rgb) in.readFully(frame);
                    for(int k=0;k<PulseReplay.SCHEDULES.length;k++){
                        boolean first=(i+k)%2==0;
                        if(first) replay(rgb,i,k,scene,policy,out);
                        ImpulseCheck.run(rgb,i,k,out,scene,pulse,impulse);
                        if(!first) replay(rgb,i,k,scene,policy,out);
                    }
                }
                for(int i=0;i<count%N;i++) in.readFully(rgb[i]);
                if(in.read()!=-1) throw new IOException("trailing video");
            } catch(IOException e) { throw new UncheckedIOException(e); }
            finally {for(byte[] frame:rgb) Arrays.fill(frame,(byte)0);}
        });
    }
}
