package dev.shiro.motion;

import static dev.shiro.motion.Anchor.*;
import static java.lang.Math.*;
import java.io.*;
import java.util.SplittableRandom;

/** Training and reproducible RGB-only playback. Output first seven floats are evaluator fields. */
final class AnchorPairs {
    static void write(DataOutputStream out,Anchor a,double x,double y,int kind) throws IOException {
        out.writeFloat((float)x);
        out.writeFloat((float)y);
        out.writeFloat(kind);
        out.writeFloat(a.x());
        out.writeFloat(a.y());
        out.writeFloat(a.distinctive()?1:0);
        out.writeFloat(a.confidence());
        for(float n:a.values()) out.writeFloat(n);
    }
    static void patch(byte[] image,int x,int y,int w,int h,byte[] src,int sx,int sy) {
        for(int j=0;j<h;j++)
            System.arraycopy(src,3*((sy+j)*W+sx),image,3*((y+j)*W+x),w*3);
    }
    static void generate(Anchor a,int seed,int stages,int size,DataOutputStream out) throws IOException {
        var b=new byte[N];
        var c=new byte[N];
        var temp=new byte[N];
        for(int g=0;g<stages;g++) {
            var scene=new Studio(seed+g,false);
            var other=new Studio(seed+g+1_000_000,false);
            var r=new SplittableRandom(seed+g+1_000_000_000);
            boolean cursor=r.nextBoolean();
            scene.render(scene.origin(),b,0,r.nextInt(),cursor);
            other.render(other.origin(),temp,0,r.nextInt(),cursor);
            a.mark(b);
            for(int j=0;j<size;j++) {
                int kind=j%10;
                var pose=scene.origin();
                double travel=r.nextDouble(.01,kind==1?.95:.53);
                pose.x+=r.nextDouble(-1,1)*travel;
                pose.z+=r.nextDouble(-1,1)*travel;
                pose.y+=r.nextDouble(-.4,.4)*travel;
                pose.zoom+=r.nextDouble(-.13,.13)*travel;
                pose.yaw+=r.nextDouble(-.34,.34);
                pose.pitch+=r.nextDouble(-.21,.21);
                if(kind==0) {pose.yaw+=r.nextDouble(-.5,.5);pose.pitch+=r.nextDouble(-.3,.3);}
                if(kind==2 || kind==8) {
                    pose.yaw=atan2(-pose.x,pose.z)+r.nextDouble(-.035,.035);
                    pose.pitch=atan2(pose.y-2,hypot(pose.x,pose.z))+r.nextDouble(-.035,.035);
                }
                var ref=scene.project(pose);
                scene.render(pose,c,r.nextInt(-9,10),r.nextInt(),cursor);
                if(kind==5) {
                    // Full scene change.
                    System.arraycopy(temp,0,c,0,N);
                } else if(kind==6) {
                    // Two indistinguishable copies in view.
                    for(int sign:new int[]{-1,1})
                        patch(c,CX-11+sign*12,CY-11,23,23,b,CX-11,CY-11);
                } else if(kind==7) {
                    // A prop eclipses the exact landmark.
                    int side=r.nextInt(4,12), d=2*side+1;
                    int x=max(0,min(W-d,(int)round(CX+ref.x)-side));
                    int y=max(0,min(H-d,(int)round(CY+ref.y)-side));
                    patch(c,x,y,d,d,temp,CX-side,CY-side);
                }
                a.measure(c);
                write(out,a,ref.x,ref.y,kind);
            }
        }
        a.clear();
        if(!a.cleared()) throw new IllegalStateException("Training cleanup");
    }
    public static void main(String[] args) throws Exception {
        try(var out=new DataOutputStream(new BufferedOutputStream(System.out))) {
            if(args[0].equals("fit") || args[0].equals("dev")) {
                Anchor a=args[0].equals("fit")?new Anchor(null):Anchor.load();
                generate(a,Integer.parseInt(args[1]),Integer.parseInt(args[2]),Integer.parseInt(args[3]),out);
            } else if(args[0].equals("pairs")) {
                var a=Anchor.load();
                var rgb=new byte[N];
                var in=new BufferedInputStream(System.in);
                while(true) {
                    int n=in.readNBytes(rgb,0,N);
                    if(n==0)break;
                    if(n!=N) throw new EOFException();
                    a.mark(rgb);
                    a.measure(rgb);
                    boolean strong=a.confident();
                    if(in.readNBytes(rgb,0,N)!=N) throw new EOFException();
                    a.measure(rgb);
                    write(out,a,0,0,strong ? 0:1);
                    out.flush();
                }
            } else if(args[0].equals("sequence")) {
                var a=new Bookmark(Anchor.load());
                var rgb=new byte[N];
                var in=new BufferedInputStream(System.in);
                int tick=0;
                while(true) {
                    int n=in.readNBytes(rgb,0,N);
                    if(n==0)break;
                    if(n!=N)throw new EOFException();
                    if(tick%40==0)a.clear();
                    var v=a.frame(rgb,tick*50_000_000L);
                    out.writeInt(v.ordinal());
                    out.writeFloat(a.x());out.writeFloat(a.y());out.flush();
                    tick++;
                }
            } else throw new IllegalArgumentException("Unknown mode");
        }
    }
}
