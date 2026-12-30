package dev.shiro.motion;

import java.io.*;
import java.nio.file.*;
import static dev.shiro.motion.FreshPixels.*;

/**
 * Original 3D test scene for the Fresh mod. An independent camera dolly makes
 * identical input available to each controller. The issued controls are sampled
 * from the game doubles, never inferred from the scripted trajectory.
 */
public final class FreshCorridor {
    static final int FRAMES=240, RESUME=126, REARM=146, HANDOFF=211;
    static final double GAP=8.4;
    static final double STONE=3.24, POST=2.72, INTERVAL=5.20, HEIGHT=4.85;

    static double fraction(double f) { return f-Math.floor(f); }
    static int seed(double u,double v) {
        return (int)Math.floor(u)*235721 ^ (int)Math.floor(v)*770309;
    }
    static int grain(double u,double v) {
        return (seed(u,v)*19349663) >>> 25;
    }
    static int clip(int x) { return Math.max(0,Math.min(x,255)); }
    static int color(int rgb,double light) {
        return clip((int)((rgb>>16)*light))<<16 | clip((int)(((rgb>>8)&255)*light))<<8 |
            clip((int)((rgb&255)*light));
    }
    static int mix(int c,int d,double t) {
        if(t<=0)return c;
        if(t>=1)return d;
        return (int)((c>>16)*(1-t)+(d>>16)*t)<<16 |
            (int)(((c>>8)&255)*(1-t)+((d>>8)&255)*t)<<8 |
            (int)((c&255)*(1-t)+(d&255)*t);
    }
    static int tiles(int base,double u,double v,double light,double distance) {
        double hu=fraction(u), hv=fraction(v);
        double join=(hu<.027||hv<.034)?.67:(hu<.052||hv<.060?1.14:1);
        double texture=grain(u,v)*.0021+grain(u*6,v*6)*.0007+grain(u*27,v*27)*.0007;
        return color(base,light*(.81+texture)*(join+(1-join)*Math.min(1,distance/20)));
    }

    static int shade(double ox,double oy,double oz,double dx,double dy,double dz,
                     double mountain) {
        double ax=Math.abs(dx), side=dx>0?1:-1;
        if(ax<.0000001) ax=.0000001;
        double ground=dy<0?-oy/dy:1000;
        double distance=Math.min(90,ground);
        double wall=(STONE-side*ox)/ax;
        int face=0;
        if(wall<distance && oy+dy*wall<HEIGHT) { distance=wall; face=1; }
        double pillar=(POST-side*ox)/ax;
        if(pillar<distance && oy+dy*pillar<HEIGHT+.40 &&
                fraction((oz+dz*pillar)/INTERVAL)<.145) {
            distance=pillar;
            face=2;
        }
        double next=INTERVAL*(1-fraction(oz/INTERVAL))/dz;
        for(; next<distance; next+=INTERVAL/dz) {
            double u=Math.abs(ox+dx*next), y=oy+dy*next;
            if(y<HEIGHT+.40 && (u>POST || y>4.48 ||
                    (u>1.80 && y>4.48-(u-1.80)*.82))) {
                distance=next;
                face=3;
            }
        }
        double obstacle=GAP*(1-fraction(oz/GAP))/dz;
        if(dy<0) {
            double top=(1.05-oy)/dy;
            if(top<distance && fraction((oz+dz*top)/GAP)<.125 &&
                    Math.abs(ox+dx*top)<1.60) {
                distance=top;
                face=4;
            }
            for(;obstacle<distance;obstacle+=GAP/dz) {
                if(oy+dy*obstacle<1.05 && Math.abs(ox+dx*obstacle)<1.60) {
                    distance=obstacle;
                    face=5;
                }
            }
        }
        double x=ox+dx*distance,y=oy+dy*distance,z=oz+dz*distance;
        double u=Math.abs(x), section=fraction(z/INTERVAL);
        if(face==0 && ground>distance) {
            int sky=mix(0xf3e8c5,0x499ace,Math.min(1,dy*1.9+.03));
            if(dy<mountain) return 0x99bac0;
            if(Math.abs(dy-.44)<.045 || Math.abs(dy-.25)<.02) {
                double cloud=Math.abs(dx+.15*dy);
                sky=mix(sky,0xfff9e9,.67*Math.max(0,1-cloud*3));
            }
            return sky;
        }
        int c;
        if(face==0) {
            double shadow=fraction((z-.34*y-.64*x)/INTERVAL);
            double light=shadow<.13?.69:1.13;
            if((x>.5 && section<.35) || u>2.7) light*=.74;
            if(u<1.54) {
                c=tiles(0x75956a,x*1.75+.40*((int)Math.floor(z*1.75)&1),z*1.75,light,distance);
                if(section<.04 && u<.93)c=color(0xf6e9ad,light);
            } else if(u<1.78 || u>2.42) {
                c=tiles(0xd1b882,u*4,z*2,light,distance);
            } else {
                double ripple=grain(x*8+fraction(z)*.6,z*22)/250.0;
                c=color(0x3b998e,(.78+ripple)*light);
            }
        } else if(face>=4) {
            if(face==4) c=tiles(0x9cab74,x*1.75,z*1.75,1.08,distance);
            else {
                c=tiles(y>.75?0x6f904a:0x7d5344,x*2.45,y*3,.96,distance);
                if(y<.16 || y>.92) c=color(0xc0a26a,.71);
                if(Math.abs(x)<.43 && Math.abs(y-.70+u*.87)<.10)c=0xffdfa3;
            }
        } else if(face==1) {
            double row=Math.floor(y*2);
            double light=(side<0?.82:1.10)*(section<.27?.71:1.0);
            int brick=y<.66||y>4.36?0x695461:0xcc8861;
            if(y>.60 && y<.70 || y>4.23&&y<4.36) brick=0xedb15f;
            c=tiles(brick,z*1.03+.52*((int)row&1),y*2,light,distance);
            double pennant=Math.abs(section-.57);
            if(pennant<.118 && y<3.85 && y>1.02+pennant*4.6) {
                int cloth=((int)Math.floor(z/INTERVAL)&1)==0?0x178787:0xab3946;
                double shape=Math.abs(y-2.59)+pennant*5.2;
                if(pennant>.10 || y>3.68 || (shape>.43&&shape<.54)) cloth=0xfcd98a;
                c=color(cloth,light*(.88+pennant));
            }
        } else {
            double h=face==2?z:x, light=face==2?(side<0?.89:1.13):.73;
            int brick=y<.84||y>4.0?0x493e50:0x845658;
            if(Math.abs(y-.89)<.106 || Math.abs(y-3.91)<.12)brick=0xf6ba61;
            c=tiles(brick,h*1.2,y*1.4,light,distance);
            if(face==3 && u>2.48&&u<2.97&&Math.abs(y-2.10)<.46) {
                c=(Math.abs(u-2.73)<.147 && Math.abs(y-2.10)<.327)?0xffe9a1:0x523743;
            }
        }
        return mix(c,0xf9e4c6,.95*distance/(distance+34));
    }

    static void render(Scene scene, byte[] rgb, int frame) {
        double oz=.52*frame+3.08, ox=.54*StrictMath.sin(frame*.095);
        double time=GAP*(fraction((oz+GAP*.45)/GAP)-.45)-.41;
        double jump=Math.max(0,1.17-.26*time*time);
        double oy=1.63+.06*StrictMath.sin(frame*.52)+jump;
        scene.player.ground=jump==0;
        double yaw=.18*StrictMath.sin(frame*.148+1.52);
        double pitch=.195+.039*StrictMath.sin(frame*.14)+.086*jump;
        double cy=StrictMath.cos(yaw),sy=StrictMath.sin(yaw);
        double cp=StrictMath.cos(pitch),sp=StrictMath.sin(pitch);
        double[] ridge=new double[W];
        for(int x=0;x<W;x++) {
            double r=(x-W*.5)/240+yaw;
            ridge[x]=.16+.073*StrictMath.sin(r*15)+.056*StrictMath.sin(r*29);
        }
        var bytes=scene.data.clear();
        for(int y=H-1;y>=0;y--) {
            double row=(H*.5-y-.5)/240;
            double dy=row*cp-sp, f=cp+row*sp;
            for(int x=0;x<W;x++) {
                double col=(x+.5-W*.5)/240;
                int c=shade(ox,oy,oz,col*cy+f*sy,dy,f*cy-col*sy,ridge[x]);
                int i=(y*W+x)*3;
                rgb[i]=(byte)(c>>16);
                rgb[i+1]=(byte)(c>>8);
                rgb[i+2]=(byte)c;
                bytes.put(rgb,i,3).put((byte)255);
            }
        }
        scene.upload();
    }

    static int source(int frame) {
        if(frame>=50 && frame<74)return frame-frame%2;
        if(frame>=74 && frame<98)return frame-(frame-74)%4;
        if(frame>=109 && frame<RESUME)return 108;
        return frame;
    }

    static void record(Path directory) throws IOException {
        try(var scene=new Scene();
            var tape=new BufferedOutputStream(Files.newOutputStream(directory.resolve("scene.rgb"),
                StandardOpenOption.CREATE_NEW));
            var log=Files.newBufferedWriter(directory.resolve("controls.csv"),StandardOpenOption.CREATE_NEW)) {
            byte[] rgb=new byte[W*H*3];
            log.write("frame,source,event,active,pressed,pitch,yaw,released\n");
            for(int n=0;n<FRAMES;n++) {
                int src=source(n);
                if(src==n) {
                    render(scene,rgb,n);
                    tape.write(rgb);
                }
                float pitch=scene.player.pitch, yaw=scene.player.yaw;
                boolean arm=n==0 || n==REARM;
                String event=arm?"J":n==HANDOFF?"mouse":"-";
                if(arm) scene.toggle.push();
                if(n==HANDOFF) scene.mouse.x++;
                scene.begin(STEP);
                int down=scene.options.down();
                pitch=scene.player.pitch-pitch;
                yaw=scene.player.yaw-yaw;
                boolean active=scene.worker.active();
                scene.release();
                if(arm) scene.toggle.down=false;
                require(active==scene.worker.active(),"unexpected cancellation");
                require(active==(n<112 || n>=REARM && n<HANDOFF),"control state at "+n);
                if(!active) scene.stopCheck();
                else if(arm) require(scene.capture.cleared(),"nonempty control at start");
                if(arm || !active || n!=src)
                    require(down==0 && pitch==0 && yaw==0,"unexpected action at "+n);
                log.write(n+","+src+","+event+","+active+","+down+","+pitch+","+yaw+","+
                        scene.options.down()+"\n");
            }
        }
    }

    public static void main(String[] args) {
        Offscreen.exercise(() -> {
            try { record(Path.of(args[0])); }
            catch(IOException e) { throw new UncheckedIOException(e); }
        });
    }
}
