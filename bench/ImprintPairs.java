package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;

/**
 * Read one strictly earlier demonstration, gap and query. The policy receives
 * only 128 x 72 RGB and the seven demonstration keys. No labels on query.
 * The archived v3.1 policy and the normal Trial guard are used unchanged.
 */
final class ImprintPairs {
    static final int N=160, GAP=20, SPAN=2*N+GAP, LEN=128*72*3;
    static final int[][] RATES={{1},{2},{4},{1,2,1,4,1,3,1,1,2,2,3,1,2,1,4},{5}};
    static final Controller.Decision OFF = new Controller.Decision(false,false,false,false,false,false,false,0,0);

    static final class Guard {
        private final Trial session=new Trial();
        private float pitch,yaw;
        private Trial.View view() {
            return new Trial.View(session,session,session,Trial.Status.READY,true,pitch,yaw,0,0);
        }
        Guard() {
            if (session.arm(view(),0)!=Trial.Status.READY) throw new AssertionError("arming");
        }
        int commit(int index, Controller.Decision action) {
            var order=session.commit(view(),action,index*50_000_000L+40_000_000L);
            pitch=order.pitch(); yaw=order.yaw();
            return order.keys();
        }
    }

    static int keys(Controller.Decision d) {
        return (d.forward()?1:0)|(d.back()?2:0)|(d.left()?4:0)|(d.right()?8:0)|
                 (d.jump()?16:0)|(d.sprint()?32:0)|(d.sneak()?64:0);
    }

    static boolean detail(byte[] rgb) {
        for (int i=3;i<LEN;i+=3)
            if(rgb[i]!=rgb[0]||rgb[i+1]!=rgb[1]||rgb[i+2]!=rgb[2])return true;
        return false;
    }

    private static void write(DataOutputStream out, Controller.Decision d, Controller c, int age,
                              int guarded) throws IOException {
        out.writeByte(age);
        out.writeByte(keys(d));
        out.writeByte(guarded);
        out.writeFloat(d.pitchDelta());
        out.writeFloat(d.yawDelta());
        // Seven key logits, seven estimates from the recurrent plan, two angular
        // estimates and four pooled movement readings. No RGB is written.
        if(age==0){
            float[] scores=c.scores(),plan=c.forecast(),scene=c.features();
            for(int i=0;i<7;i++)out.writeFloat(scores[i]);
            for(int i=0;i<7;i++)out.writeFloat(plan[i]);
            for(int i=9;i<11;i++)out.writeFloat(plan[i]);
            for(int i=240;i<244;i++)out.writeFloat(scene[i]);
        }else{
            for(int i=0;i<20;i++)out.writeFloat(0);
        }
    }

    private static void query(byte[][] rgb,Controller c,Drift drift,int row,int rate,
                              Controller.Lesson lesson,DataOutputStream out) throws IOException {
        c.reset();drift.clear();
        if(lesson!=null)c.useLesson(lesson);
        int next=0,shown=-1,age=-1,cycle=7*row;
        boolean live=true;
        Guard guard=new Guard();
        int[] schedule=RATES[rate];
        for(int t=0;t<N;t++){
            if(t==next){
                age=shown>=0 && Arrays.equals(rgb[t],rgb[shown]) ? age+1 : 0;
                shown=t;
                next+=schedule[cycle++%schedule.length];
            }else age++;
            if(age>=4||!detail(rgb[shown])) live=false;
            Controller.Decision d=OFF;
            if(live) {
                if(age>0)drift.repeat();
                else d=drift.fresh(c,c.tick(rgb[shown]));
            }
            if((t==0||age>0||!live)&&!OFF.equals(d))throw new AssertionError("stale command");
            int bits=live?guard.commit(t,d):0;
            write(out,d,c,live?age:-1,bits);
        }
        c.reset();drift.clear();
    }

    public static void main(String[] args)throws IOException {
        int count=Integer.parseInt(args[0]);
        if(count<SPAN || count>20000) throw new IllegalArgumentException("length");
        Controller c=Controller.load();
        Drift drift=Drift.load();
        byte[][] rgb=new byte[N][LEN];
        try(var input=new DataInputStream(new BufferedInputStream(System.in));
            var labels=new DataInputStream(new BufferedInputStream(new FileInputStream(args[1])));
            var output=new DataOutputStream(new BufferedOutputStream(System.out))) {
            for(int k=0;k<count/SPAN;k++){
                var lesson=new Controller.Lesson();
                Guard guard=new Guard();
                for(int i=0;i<N;i++){
                    input.readFully(rgb[0]);
                    var d=drift.fresh(c,c.tick(rgb[0]));
                    write(output,d,c,0,guard.commit(i,d));
                    c.teach(lesson,labels.readUnsignedByte());
                }
                if(!lesson.ready())throw new AssertionError("empty lesson");
                c.reset();drift.clear();
                for(int i=0;i<GAP;i++)input.readFully(rgb[0]);
                for(byte[] frame:rgb)input.readFully(frame);
                for(int i=0;i<RATES.length;i++){
                    query(rgb,c,drift,k,i,null,output);
                    query(rgb,c,drift,k,i,lesson,output);
                }
                lesson.erase();
                if(lesson.ready())throw new AssertionError("incomplete deletion");
            }
            for(int i=0;i<count%SPAN;i++)input.readFully(rgb[0]);
            if(input.read()!=-1 || labels.read()!=-1)throw new IOException("alignment");
        } finally {
            c.reset();drift.clear();
            for(byte[] f:rgb)Arrays.fill(f,(byte)0);
        }
    }
}
