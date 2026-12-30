package dev.shiro.motion;

import static dev.shiro.motion.Anchor.*;
import static dev.shiro.motion.Glance.*;
import static java.lang.Math.*;
import java.io.*;
import java.util.SplittableRandom;

/**
 * Camera and obstacles are simulated in the isolated Studio. Walking controls
 * come only from the scenario script. The scored decisions are RGB camera turns.
 */
final class GlanceLoop {
    static final String[] CASES={"normal","blink","out","change","copy","two","fixed","stalled","halt","removed","blank","relit","washed"};
    static final int LENGTH=17,EVENT=6;
    static void tick(Studio scene, Studio other, Glance model,int mode,int hz,DataOutputStream out)throws IOException {
        byte[] photo=new byte[N],origin=new byte[N],last=new byte[N],prop=new byte[N];
        var rider=scene.origin();
        var rand=new SplittableRandom(scene.seed+9_000_000L);
        var yaw=rider.yaw;
        var pitch=rider.pitch;
        double cx=0,cy=0;
        long time=0;
        int sign=rand.nextBoolean()?1:-1;
        boolean recover=mode==1||mode==2||mode==7;
        int start=hz==2?8:EVENT,due=0;
        int stride=hz==0?1:hz==1?2:hz==2?4:rand.nextInt(1,5);
        model.mark();
        boolean enabled=true;
        boolean primed=false;
        int rx=sign*rand.nextInt(5,21), ry=rand.nextInt(-9,12);
        for(int i=0;i<LENGTH;i++) {
            double s=sin(i*.16);
            rider.x=scene.bx+sign*.3*s;
            rider.z=scene.normal-.17*s;
            rider.y=scene.by+.045*sin(i*.8);
            rider.yaw=yaw+cx+sign*(.095*s+(i>=7?.089:0));
            rider.pitch=pitch+cy+.032*sin(i*.31);
            boolean issue=(mode!=0&&i==start) || (i>=start&&(mode==3||mode==4||mode==5||mode==6||mode==8||mode==9||mode==10||mode==11||mode==12));
            if(issue&&(mode==2||mode==9))rider.yaw=yaw+sign*1.48;
            var truth=scene.project(rider);
            boolean outside=!truth.visible;
            if(issue&&mode==2&&!outside)throw new IllegalStateException("Failed to leave viewport");
            boolean eligible=i>=due;
            int step=stride;
            if(hz==3) {
                if(i<start)step=i==0?1:i==1?2:3;
                if(i>start)step=1+Math.floorMod(scene.seed+31*i,4);
            }
            // Schedule the event on a real sampled tick. Recovery is assessed at
            // the very next delivered observation, even at low frame rates.
            if(i==start&&!eligible)throw new IllegalStateException("Missed challenge");
            int status=-1;
            float x=0,y=0;
            long nanos=0;
            boolean fired=false,confident=false;
            if(eligible&&enabled) {
                due=i+step;
                scene.render(rider,photo,i-5,i+1,true);
                if(i==0)System.arraycopy(photo,0,origin,0,N);
                if(issue)switch(mode) {
                    case 0,2,9 -> {}
                    case 1 -> { // Only a single occluded image.
                        other.render(other.origin(),prop,0,9,false);
                        AnchorPairs.patch(photo,CX-20,CY-18,41,37,prop,CX-20,CY-18);
                    }
                    case 3 -> other.render(other.origin(),photo,0,13+i,true);
                    case 4,11,12 -> {
                        other.render(other.origin(),photo,0,13+i,true);
                        // An isolated copy of the old central tile on a different facade.
                        int span=mode==12?13:10;
                        AnchorPairs.patch(photo,CX+rx-span,CY+ry-span,2*span+1,2*span+1,
                                          origin,CX-span,CY-span);
                        if(mode==11||mode==12){
                            for(int z=0;z<N;z++)
                                photo[z]=(byte)(((photo[z]&255)*93+530)/100);
                        }
                    }
                    case 5 -> {
                        for(int side:new int[]{-1,1})
                            AnchorPairs.patch(photo,CX-10+side*12,CY-10,21,21,origin,CX-10,CY-10);
                    }
                    case 6 -> System.arraycopy(last,0,photo,0,N);
                    case 7 -> System.arraycopy(last,0,photo,0,N);
                    case 8 -> enabled=false;
                    case 10 -> scene.blanket(photo);
                    default -> throw new IllegalStateException();
                }
                if(enabled) {
                    long before=System.nanoTime();
                    status=model.step(photo,time);
                    nanos=System.nanoTime()-before;
                    confident=model.valid();
                    x=model.x();y=model.y();
                    if(i==0)primed=confident;
                    if(confident && hypot(x,y)>.65) {
                        fired=true;
                        double dx=Survey.clip(atan(x/50)*.87,.11);
                        double dy=Survey.clip(atan(y/50)*.87,.09);
                        cx+=dx;cy+=dy;rider.yaw+=dx;rider.pitch+=dy;
                    }
                    if(status==LOST || status==STALE)enabled=false;
                } else model.mark();
                System.arraycopy(photo,0,last,0,N);
            }
            var result=scene.project(rider);
            int next=start+stride;
            int flags=(fired?1:0)|(confident?2:0)|(eligible?4:0)|(outside?8:0)|(primed?16:0)|
                      (issue?32:0)|(recover&&i==next?64:0);
            out.writeInt(flags);out.writeInt(status);
            out.writeFloat((float)truth.x);out.writeFloat((float)truth.y);
            out.writeFloat(x);out.writeFloat(y);
            out.writeFloat((float)hypot(result.x,result.y));
            out.writeInt((int)min(2_000_000_000,nanos));
            time+=STEP;
        }
        model.mark();
        if(!model.cleared())throw new AssertionError("Expired");
    }
    public static void main(String[] args)throws Exception {
        int seed=Integer.parseInt(args[0]),count=Integer.parseInt(args[1]);
        boolean shift=Boolean.parseBoolean(args[2]);
        var strategies=new Glance[]{new Glance(Anchor.load(),false),new Glance(Anchor.load(),true)};
        try(var data=new DataOutputStream(new BufferedOutputStream(System.out));
            var sink=new DataOutputStream(OutputStream.nullOutputStream())) {
            for(int i=-2;i<count;i++) {
                var scene=new Studio(seed+i,shift);
                var other=new Studio(seed+i+1_000_000,shift);
                for(int hz=0;hz<4;hz++)for(int mode=0;mode<CASES.length;mode++)
                    for(var model:strategies)tick(scene,other,model,mode,hz,i<0?sink:data);
            }
        }
    }
}
