package dev.shiro.motion;

import java.util.SplittableRandom;
import static dev.shiro.motion.Anchor.*;
import static java.lang.Math.*;

/**
 * Original observatory scene. A pinhole camera moves on a balcony in front of
 * a hand-coded tiled facade. The rendering code and ground truth are confined
 * to the desktop lab and the benchmark. They are never in the mod.
 */
final class Studio {
    static final int SIZE=512, LEVELS=4;
    private final int[][] texture=new int[LEVELS][];
    final double focal,bx,by,normal;
    final int deck,roof,sky,haze,ink,panel, stripe;
    final double periodX,periodY;
    final int seed;
    private int flat;
    private static final int[][] COLORS={
        {0x31425b,0x283753,0x394472,0xfb9c7d,0x111c35,0xf7ba4f,0x61dfd5},
        {0x85958d,0xc8bfae,0x3675a0,0xede0d5,0x2f4350,0x266085,0xf29e37},
        {0x445163,0x302633,0x5b5381,0xf8b072,0x202036,0xe3575b,0xedd8a0},
        {0x424452,0x417370,0x2a7185,0xe3d9ad,0x202b3b,0xcb674b,0xebe5cf},
        {0x3e5565,0x243843,0x162344,0x6caac5,0x151c2d,0x55b4be,0xeaf29e},
        {0x334157,0x253645,0x548799,0xfbccc7,0x2c3241,0xca817b,0x72ebca},
        {0x806d67,0x373345,0x473464,0xeb8b64,0x251c30,0x93c188,0xffb964}
    };

    Studio(int seed,boolean shift) {
        this.seed=seed;
        var rand=new SplittableRandom(seed);
        int[] t=COLORS[rand.nextInt(shift?4:0,shift?7:4)];
        deck=t[0]; roof=t[1]; sky=t[2]; haze=t[3]; ink=t[4]; panel=t[5]; stripe=t[6];
        bx=rand.nextDouble(-2.6,2.6);
        by=rand.nextDouble(1.1,2.9);
        normal=rand.nextDouble(2.9,5.4);
        focal=36/tan(toRadians(rand.nextDouble(shift?77:58,shift?88:76)*.5));
        rand.nextDouble(); // reserved draw for earlier texture scale
        periodX=rand.nextDouble(.8,1.45);
        periodY=rand.nextDouble(.9,1.5);
        makeTexture(rand,shift);
    }

    static int mix(int a,int b,int m) {
        int rb=(((a&0xff00ff)*(256-m)+(b&0xff00ff)*m)>>>8)&0xff00ff;
        return rb|((((a&0xff00)*(256-m)+(b&0xff00)*m)>>>8)&0xff00);
    }
    private void makeTexture(SplittableRandom r,boolean shift) {
        texture[0]=new int[SIZE*SIZE];
        int[] names={ink,panel,roof,stripe,haze};
        for(int row=0;row<8;row++) for(int col=0;col<8;col++) {
            int a=names[r.nextInt(5)],b=names[r.nextInt(5)];
            int face=mix(a,deck,r.nextInt(80)), letter=mix(b,stripe,r.nextInt(110));
            int shape=r.nextInt(shift?5:0,shift?8:5);
            int rotation=r.nextInt(4),cx=r.nextInt(-6,7),cy=r.nextInt(-6,7);
            int rad=r.nextInt(13,24), l=r.nextInt(3,10);
            for(int y=0;y<64;y++) for(int x=0;x<64;x++) {
                int u=(rotation%2==0 ? x:y)-32-cx;
                int v=(rotation%2==0 ? y:x)-32-cy;
                if(rotation>1) v=-v;
                int absU=abs(u),absV=abs(v),k=u*u+v*v;
                boolean badge=switch(shape) {
                    case 0 -> k<rad*rad && (k>(rad-l)*(rad-l)||v>l);
                    case 1 -> abs(absU+absV-rad)<l;
                    case 2 -> absU<rad && abs(absV-l)<l && (v<0 || u>0);
                    case 3 -> absU<rad && abs(v+absU-l)<l;
                    case 4 -> absU<rad && absV<rad && (u<-rad+l || v>rad-l || absU<l);
                    case 5 -> absU<rad && absV<rad && (v>u-l && v<u+2*l || absU<l);
                    case 6 -> absU<rad && absV<rad && (v>l || absU>l);
                    default -> absU+absV<rad && (u>0||v<0);
                };
                int c=badge?letter:face;
                if(x<2 || y<2 || x>=62 || y>=62)c=ink;
                else if(x<6||y<6)c=mix(c,ink,86);
                else if(x>59||y>59)c=mix(c,haze,62);
                else if(x>43 && y>50 && y<55 && x<57)c=letter;
                texture[0][(64*row+y)*SIZE+64*col+x]=mix(c,(x+y)%8<4?0xffffff:0,3);
            }
        }
        for(int l=1,d=SIZE/2;l<LEVELS;l++,d/=2) {
            int[] src=texture[l-1],dst=texture[l]=new int[d*d];
            for(int y=0;y<d;y++) for(int x=0;x<d;x++) {
                int p=y*(4*d)+2*x;
                dst[y*d+x]=mix(mix(src[p],src[p+1],128),mix(src[p+2*d],src[p+2*d+1],128),128);
            }
        }
        flat=r.nextInt(0x252525,0xe6e6e6);
    }
    private int mural(double x,double y,int level) {
        int d=SIZE>>level,m=d-1;
        double h=(x*64/periodX+221+seed%41)/(1<<level);
        double v=(391-y*64/periodY+seed%51)/(1<<level);
        int a=(int)floor(h), b=(int)floor(v),u=(int)((h-a)*256),w=(int)((v-b)*256);
        int[] src=texture[level];
        int left=a&m,right=(a+1)&m,up=(b&m)*d,down=((b+1)&m)*d;
        return mix(mix(src[up+left],src[up+right],u),mix(src[down+left],src[down+right],u),w);
    }
    private int sky(double a,double y) {
        int t=(int)min(256,max(0,256-410*(y-.13)));
        int c=mix(sky,haze,t);
        double edge=(.32-abs(a+.23)*.55);
        if(y<edge || y<.26-abs(a+.92)*.44 || y<.30-abs(a-.79)*.51)
            c=mix(roof,haze,y<edge-.03?70:103);
        if(y<.11-abs(a+.37)*.08)c=mix(ink,sky,63);
        return c;
    }
    static final class Pose {
        double x,y,z,yaw,pitch,zoom=1;
        Pose(double x,double y,double z) {
            this.x=x;this.y=y;this.z=z;
            yaw=atan2(-x,z);pitch=atan2(y-2,hypot(x,z));
        }
    }
    Pose origin(){return new Pose(bx,by,normal);}
    static final class Target {
        double x,y;
        boolean visible;
    }
    Target project(Pose camera) {
        var result=new Target();
        double sy=sin(camera.yaw),cy=cos(camera.yaw),sp=sin(camera.pitch),cp=cos(camera.pitch);
        double tx=-camera.x, ty=2-camera.y, tz=camera.z;
        double rx=cy*tx-sy*tz, rz=sy*tx+cy*tz, ry=cp*ty+sp*rz;
        double depth=cp*rz-sp*ty, f=focal*camera.zoom;
        result.x=f*rx/depth;
        result.y=-f*ry/depth;
        result.visible=depth>0 && abs(result.x)<CX && abs(result.y)<CY;
        return result;
    }
    private int floorTint(double x,double z) {
        double a=x/1.3,b=z/1.12;
        int h=(int)floor(a),v=(int)floor(b);
        int t=((v+h)&1)==0 ? deck:mix(deck,roof,80);
        if(a-h<.028 || b-v<.03)t=mix(t,ink,110);
        if(v==0)t=mix(t,ink,66);
        else if(v==2 && b-v<.18)t=mix(t,stripe,170);
        return t;
    }
    // Rendering has no access to inferred offsets. Center truth stays with the evaluator.
    void render(Pose c,byte[] rgb,int lighting,int noise,boolean reticle) {
        double cy=cos(c.yaw),sy=sin(c.yaw),sp=sin(c.pitch),cp=cos(c.pitch);
        double f=focal*c.zoom;
        int level=max(0,min(LEVELS-1,(int)(log(64*c.z/(f*periodX))/log(2)-.15)));
        int seed=this.seed^noise;
        for(int y=0,k=0;y<H;y++) {
            double v=(CY-.5-y)/f, dy=cp*v-sp, dz0=cp+sp*v;
            for(int x=0;x<W;x++) {
                double u=(x+.5-CX)/f, dx=cy*u+sy*dz0, dz=cy*dz0-sy*u;
                double t=c.z/dz, sx=c.x+t*dx, h=c.y+t*dy;
                int color;
                if(dz<=.001||abs(sx)>7.7 ||h>4.2) {
                    if(dy<0) {
                        double q=-c.y/dy;
                        color=floorTint(c.x+q*dx,c.z-q*dz);
                    } else color=sky(dx,dy);
                } else if(h<0) {
                    double q=-c.y/dy;
                    color=floorTint(c.x+q*dx,c.z-q*dz);
                } else if(h>3.92) color=h>4.06?ink:stripe;
                else if(h<.28) color=h<.15?ink:roof;
                else if(abs(sx)>7.33) color=roof;
                else color=mural(sx,h,level);
                if(lighting!=0) color=mix(color,lighting>0?haze:0,abs(lighting));
                if(noise!=0) {
                    seed=seed*1664525+1013904223;
                    color=mix(color,seed>>>8,4);
                }
                if(reticle && min(abs(x-CX),abs(y-CY))==0 && abs(x-CX)+abs(y-CY)<2)
                    color^=0xbfbfbf;
                rgb[k++]=(byte)(color>>16);rgb[k++]=(byte)(color>>8);rgb[k++]=(byte)color;
            }
        }
    }
    void blanket(byte[] image) {
        for(int i=0;i<N;i+=3) {
            image[i]=(byte)(flat>>16);image[i+1]=(byte)(flat>>8);image[i+2]=(byte)flat;
        }
    }
}
