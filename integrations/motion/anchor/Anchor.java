package dev.shiro.motion;

import java.io.*;
import java.util.Arrays;

/**
 * Short-lived image bookmark. Tracks a specific patch from the first image.
 * The reference is never replaced by a prediction, even at high confidence.
 * No access to world coordinates, entities, input devices or user profiles.
 */
final class Anchor {
    static final int W=128, H=72, N=W*H*3, CX=W/2, CY=H/2;
    static final int DX=24, DY=15, STRIDE=DX*2+1, RANGE=STRIDE*(DY*2+1);
    private static final int R=9, MAX=(2*R+1)*(2*R+1), Q=12;
    static final int CHANNELS=32, HIDDEN=20;
    static final float MIN_CONFIDENCE=0.94f;
    static final int MAGIC=0x53484131;
    private final int[] gray=new int[W*H], kernel=new int[W*H], offsets=new int[MAX];
    private final byte[] reference=new byte[N];
    private final int[] coarse=new int[RANGE], sparse=new int[MAX];
    private final int[] dx=new int[MAX], dy=new int[MAX];
    private final int[] ref=new int[MAX], color=new int[3];
    private final float[] mean, scale, a, b, w;
    private final float bias;
    private final float[] features=new float[CHANNELS];
    private final float[] hidden=new float[HIDDEN];
    private boolean ready;
    private float ax,ay,confidence;
    private int n,ns;
    private int first, other;
    private final int center=CY*W+CX;

    static Anchor load() {
        try (var data=Anchor.class.getResourceAsStream("/shiro/anchor.bin")) {
            if(data==null) throw new IOException("Missing bookmark");
            return new Anchor(new DataInputStream(new BufferedInputStream(data)));
        } catch(IOException error) {
            throw new IllegalStateException("Invalid bookmark",error);
        }
    }
    Anchor(DataInputStream input) throws IOException {
        if(input==null) { // Only the offline generator can request features without learned weights.
            mean=scale=a=b=w=null;
            bias=0;
        } else {
            if(input.readInt()!=MAGIC) throw new IOException("Bookmark version");
            mean=read(input,CHANNELS);
            scale=read(input,CHANNELS);
            for(float m:scale) if(m<=0||m>100.001f) throw new IOException("Bookmark scale");
            a=read(input,CHANNELS*HIDDEN);
            b=read(input,HIDDEN);
            w=read(input,HIDDEN);
            bias=read(input,1)[0];
            if(input.read()!=-1) throw new IOException("Unexpected trailing data");
        }
        for(int y=-R;y<=R;y++) for(int x=-R;x<=R;x++) {
            int r=x*x+y*y;
            // Skip a central reticle and the square corners.
            if(r<5 || r>R*R+2) continue;
            dx[n]=x;
            dy[n]=y;
            offsets[n]=y*W+x;
            if((x&1)==0 && (y&1)==0) sparse[ns++]=offsets[n];
            n++;
        }
    }
    private static float[] read(DataInputStream in,int size) throws IOException {
        var v=new float[size];
        for(int i=0;i<size;i++) {
            v[i]=in.readFloat();
            if(!Float.isFinite(v[i]) || Math.abs(v[i])>1024) throw new IOException("Bookmark matrix");
        }
        return v;
    }
    private void image(byte[] rgb) {
        if(rgb.length!=N) throw new IllegalArgumentException("Expected 128 x 72 RGB");
        for(int i=0,p=0; i<W*H;i++,p+=3) {
            gray[i]=((rgb[p]&255)*2+(rgb[p+1]&255)*5+(rgb[p+2]&255)+4)>>3;
        }
        // Attenuate codec noise, thin reticles and high-frequency texture.
        for(int y=CY-DY-Q; y<=CY+DY+Q;y++) {
            int left=y*W+CX-DX-Q;
            for(int p=left;p<=left+2*(DX+Q);p++)
                kernel[p]=(4*gray[p]+gray[p-1]+gray[p+1]+gray[p+W]+gray[p-W]+4)>>3;
        }
        Arrays.fill(gray,0);
    }
    void mark(byte[] rgb) {
        clear();
        image(rgb);
        System.arraycopy(rgb,0,reference,0,N);
        System.arraycopy(kernel,0,saved,0,kernel.length);
        int min=255,max=0; long sum=0,var=0,xx=0,xy=0,yy=0;
        for(int i=0;i<n;i++) {
            int p=center+offsets[i], v=kernel[p];
            ref[i]=v;
            min=Math.min(min,v);
            max=Math.max(max,v);
            sum+=v;
            var+=v*v;
            int gx=kernel[p+1]-kernel[p-1],gy=kernel[p+W]-kernel[p-W];
            xx+=gx*gx;xy+=gx*gy;yy+=gy*gy;
        }
        double s=(double)sum/n;
        features[0]=(float)Math.sqrt(Math.max(0,(double)var/n-s*s));
        features[1]=max-min;
        features[2]=(float)Math.sqrt((double)(xx+yy)/n);
        features[3]=(float)(Math.sqrt(Math.max(0,0.5*(xx+yy-Math.hypot(xx-yy,2.*xy))/n)));
        features[4]=features[3]/Math.max(0.1f,features[2]);
        features[5]=(float)s;
        ready=true;
    }
    private int scan() {
        int best=Integer.MAX_VALUE, index=0;
        for(int y=0,i=0;y<=2*DY;y++) {
            int left=center+(y-DY)*W-DX;
            for(int x=0;x<=2*DX;x++,i++) {
                int p=left+x,value=0;
                for(int k=0;k<ns;k++) {
                    int o=sparse[k];
                    value+=Math.abs(kernel[p+o]-base(o));
                }
                coarse[i]=value;
                if(value<best) {best=value; index=i;}
            }
        }
        return index;
    }
    private int base(int offset) {
        return saved[center+offset];
    }
    private final int[] saved=new int[W*H];
    private int match(int p) {
        int cost=0;
        for(int i=0;i<n;i++) cost+=Math.abs(kernel[p+offsets[i]]-ref[i]);
        return cost;
    }
    private static float delta(int l,int m,int r) {
        if(l<=m || r<=m) return 0;
        return (l-r)/(2f*(l+r-2*m));
    }
    // Linearize the two patches half-way between the integer offsets.
    // Least squares is invariant to a small additive change of illumination
    // after centering all three columns. The normal matrix uses both images.
    private void refine(int p,int ix,int iy) {
        long xx=0,xy=0,yy=0,xt=0,yt=0,u=0,v=0,w=0;
        for(int i=0;i<n;i++) {
            int q=center+offsets[i],r=p+offsets[i];
            int x=saved[q+1]-saved[q-1]+kernel[r+1]-kernel[r-1];
            int y=saved[q+W]-saved[q-W]+kernel[r+W]-kernel[r-W];
            int t=4*(ref[i]-kernel[r]);
            xx+=x*x;xy+=x*y;yy+=y*y;xt+=x*t;yt+=y*t;
            u+=x;v+=y;w+=t;
        }
        double a=n*xx-u*u,b=n*xy-u*v,c=n*yy-v*v;
        double d=n*xt-u*w,e=n*yt-v*w,det=a*c-b*b;
        if(det<=.003*(a+c)*(a+c)) return;
        double dx=(d*c-e*b)/det,dy=(e*a-d*b)/det;
        if(Math.max(Math.abs(dx),Math.abs(dy))>.9) return;
        ax=(float)(.72*(ix+dx)+.28*ax);
        ay=(float)(.72*(iy+dy)+.28*ay);
    }
    void measure(byte[] rgb) {
        if(!ready) throw new IllegalStateException("No image bookmark");
        image(rgb);
        int index=scan(), bx=index%STRIDE, by=index/STRIDE;
        int best=Integer.MAX_VALUE, px=0,py=0;
        for(int y=Math.max(0,by-1);y<=Math.min(2*DY,by+1);y++)
            for(int x=Math.max(0,bx-1);x<=Math.min(2*DX,bx+1);x++) {
                int score=match(center+(y-DY)*W+x-DX);
                if(score<best) {best=score;px=x;py=y;}
            }
        int p=center+(py-DY)*W+px-DX;
        int l=match(p-1),r=match(p+1),u=match(p-W),d=match(p+W);
        ax=px-DX+delta(l,best,r);
        ay=py-DY+delta(u,best,d);
        first=coarse[index];
        other=Integer.MAX_VALUE;
        int near=Integer.MAX_VALUE;
        int average=0,possible=0;
        for(int i=0;i<RANGE;i++) {
            int x=i%STRIDE-px,y=i/STRIDE-py, dist=x*x+y*y;
            int score=coarse[i];
            if(dist>=36) other=Math.min(other,score);
            if(dist>=9) near=Math.min(near,score);
            average+=score;
            if(score<(first+2*ns)*1.35f) possible++;
        }
        int inner=0,innerCount=0,sd=0,under=0,over=0,changed=0;
        int absolute=0,cost=0,gx=0,gy=0;
        Arrays.fill(color,0);
        for(int i=0;i<n;i++) {
            int o=offsets[i],bill=kernel[p+o]-ref[i], e=Math.abs(bill);
            int radius=dx[i]*dx[i]+dy[i]*dy[i];
            if(radius<=25) { inner+=e;innerCount++; }
            sd+=bill*bill;
            under+=bill;
            if(e>20)over++;
            if(e>5) changed++;
            int a=center+o,b=p+o;
            gx+=Math.abs(saved[a+1]-saved[a-1]-kernel[b+1]+kernel[b-1]);
            gy+=Math.abs(saved[a+W]-saved[a-W]-kernel[b+W]+kernel[b-W]);
            for(int j=0;j<3;j++) {
                int k=(rgb[3*b+j]&255)-(reference[3*a+j]&255);
                absolute+=Math.abs(k);
                color[j]+=k;
            }
            cost+=Math.min(e,10);
        }
        float f=n, error=best/f;
        features[6]=error;
        features[7]=(float)first/ns;
        features[8]=(float)other/ns;
        features[9]=(float)near/ns;
        features[10]=(float)(other-first)/ns;
        features[11]=(first+ns)/(float)(other+ns);
        features[12]=(float)average/(RANGE*ns);
        features[13]=(float)Math.log1p(possible);
        features[14]=error/(features[0]+1);
        features[15]=error/(features[3]+1);
        features[16]=Math.abs(ax);
        features[17]=Math.abs(ay);
        features[18]=(Math.min(l,r)-best)/f;
        features[19]=(Math.min(u,d)-best)/f;
        features[20]=(l+r+u+d-4*best)/f;
        features[21]=inner/(float)innerCount;
        features[22]=(float)Math.sqrt(sd/f);
        features[23]=Math.abs(under)/f;
        features[24]=over/f;
        features[25]=changed/f;
        features[26]=cost/f;
        features[27]=(gx+gy)/f;
        features[28]=absolute/(3*f);
        features[29]=(Math.abs(color[0])+Math.abs(color[1])+Math.abs(color[2]))/(3*f);
        features[30]=(float)match(center)/n;
        features[31]=(float)(near-first)/ns;
        confidence=0;
        if(mean!=null) confidence=predict();
        if(mean!=null) refine(p,px-DX,py-DY);
    }
    private float predict() {
        float score=bias;
        for(int i=0;i<HIDDEN;i++) {
            float s=b[i];
            for(int j=0;j<CHANNELS;j++) {
                float z=(features[j]-mean[j])*scale[j];
                s+=Math.min(6,Math.max(-6,z))*a[i*CHANNELS+j];
            }
            hidden[i]=(float)Math.tanh(s);
            score+=w[i]*hidden[i];
        }
        return (float)(1/(1+Math.exp(-score)));
    }
    boolean distinctive() {
        return ready && features[0]>=4 && features[3]>=2.0f && other-first>=ns &&
            Math.abs(ax)<DX-.5f && Math.abs(ay)<DY-.5f;
    }
    boolean confident() {
        return distinctive() && confidence>=MIN_CONFIDENCE;
    }
    float x(){return ax;}
    float y(){return ay;}
    float confidence(){return confidence;}
    float[] values(){return features.clone();}
    void clear() {
        ready=false;
        ax=ay=confidence=0;
        first=other=0;
        for(int[] a:new int[][] {gray,kernel,ref,color,saved,coarse}) Arrays.fill(a,0);
        Arrays.fill(reference,(byte)0);
        Arrays.fill(features,0f);
        Arrays.fill(hidden,0f);
    }
    boolean cleared() {
        if(ready || ax!=0 || ay!=0 || confidence!=0 || first!=0 ||other!=0)return false;
        for(int[] a:new int[][] {gray,kernel,ref,color,saved,coarse}) for(int v:a) if(v!=0)return false;
        for(byte v:reference) if(v!=0)return false;
        for(float v:features) if(v!=0)return false;
        for(float v:hidden) if(v!=0)return false;
        return true;
    }
}
