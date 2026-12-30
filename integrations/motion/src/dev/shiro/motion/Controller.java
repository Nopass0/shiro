package dev.shiro.motion;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.Arrays;
import java.util.Objects;

/**
 * One causal policy instance per stream, 20 Hz. No calls to Minecraft, no
 * native dependencies, no file access beyond the bundled model resource.
 * Camera outputs are relative degrees per tick, vertical then horizontal.
 */
public final class Controller {
    public record Decision(boolean forward, boolean back, boolean left, boolean right,
            boolean jump, boolean sprint, boolean sneak, float pitchDelta, float yawDelta) {}
    public static final int WIDTH = 128;
    public static final int HEIGHT = 72;
    private static final int W=64, H=36, N=W*H, D=244;
    private static final int KEYS=9, BINS=15, AUX=11, OUT=KEYS+2*BINS;
    private static final float[] CENTER={-18,-9.6f,-4.8f,-2.4f,-1.2f,-.6f,-.15f,0,
            .15f,.6f,1.2f,2.4f,4.8f,9.6f,18};
    private static final Decision IDLE = new Decision(false,false,false,false,false,false,false,0,0);
    private final int h,e;
    private final boolean hasPlan;
    private final float[] ew,eb,iw,hw,ib,hb,pw,pb,mw,mb,cut;
    private final float[] state,vector,intermediate,inputGate,hiddenGate,logits;
    private final float[] prediction=new float[AUX];
    private final float[] feature=new float[D];
    private final int[] grid=new int[81];
    private byte[] previous=new byte[N*3/2],current=new byte[N*3/2];
    private boolean valid, usingLesson, sampled;
    private final Timing timing;
    private final float pitchGain, yawGain;
    private final int[] held=new int[7];
    private final float[] offset=new float[7];

    /**
     * Exactly one deliberately demonstrated sequence. Separate from the
     * recurrent network. No pixels, poses or sequence of keys are retained.
     * The player's inputs may teach only the seven movement biases.
     */
    static final class Lesson {
        static final int FRAMES=160;
        private final float[] residual=new float[7], information=new float[7];
        private int frames;
        private boolean joint;
        void observe(float[] raw, int keys) { observe(raw,keys,null); }

        private void observe(float[] raw, int keys, Timing timing) {
            if (frames>=FRAMES || (keys&~127)!=0 || raw.length<7)
                throw new IllegalArgumentException("Invalid demonstration");
            for(int i=0;i<7;i++) {
                if (!Float.isFinite(raw[i])) throw new IllegalArgumentException("Invalid output");
            }
            if (frames==0) joint=timing!=null;
            if (joint!=(timing!=null)) throw new IllegalStateException("Changed policy");
            if (++frames==1) return;
            for(int i=0;i<7;i++) {
                // In Timing, the joint policy is responsible for these two
                // keys. Their marginals must be measured before utility costs.
                float p=joint && i==0 ? timing.walk :
                        joint && i==4 ? timing.jump : sigmoid(raw[i]);
                residual[i]+=((keys>>i)&1)-p;
                information[i]+=p*(1f-p);
            }
        }
        boolean ready() { return frames==FRAMES; }
        float bias(int i) {
            if (!ready()) throw new IllegalStateException("Incomplete demonstration");
            float v=joint && (i==0 || i==4)
                    ? 0.25f*residual[i]/(1f+information[i])
                    : 0.65f*residual[i]/(8f+information[i]);
            return Math.max(-1.25f,Math.min(1.25f,v));
        }
        void erase() {
            frames=0;
            joint=false;
            Arrays.fill(residual,0f);
            Arrays.fill(information,0f);
        }
    }

    void teach(Lesson demo,int keys) {
        if (!valid || sampled || usingLesson) throw new IllegalStateException("Expected a fresh demonstration");
        demo.observe(logits,keys,timing);
        sampled=true;
    }

    void useLesson(Lesson demo) {
        if (valid || usingLesson || !demo.ready() || demo.joint!=(timing!=null))
            throw new IllegalStateException("Wrong trial state");
        usingLesson=true;
        for(int i=0;i<7;i++) offset[i]=demo.bias(i);
        if (timing!=null) timing.personalize(offset[0],offset[4]);
    }

    float adjustment(int i) { return offset[i]; }

    public static Controller load() {
        try (InputStream raw=Controller.class.getResourceAsStream("/shiro/motion.bin")) {
            if(raw==null) throw new IllegalStateException("Missing motion weights");
            return read(raw);
        } catch (IOException e) {
            throw new IllegalStateException("Invalid motion weights", e);
        }
    }
    static Controller read(InputStream raw) throws IOException {
        return new Controller(new DataInputStream(new BufferedInputStream(raw)));
    }
    private static float[] values(DataInputStream in,int n) throws IOException {
        float[] x=new float[n];
        for (int i=0;i<n;i++) {
            float v=in.readFloat();
            if (!Float.isFinite(v)||Math.abs(v)>100) throw new IOException("Bad weight");
            x[i]=v;
        }
        return x;
    }
    private Controller(DataInputStream in) throws IOException {
        int version=in.readInt();
        if ((version!=0x534d5431 && version!=0x534d5432) || in.readInt()!=D) throw new IOException("Unknown model");
        h=in.readInt(); e=in.readInt();
        int plan=in.readInt();
        if (h<8 || h>256 || e<8 || e>256 || (plan!=0 && plan!=1)) throw new IOException("Dimensions");
        hasPlan=plan==1;
        cut=values(in,7);
        for(float c:cut) if(c<.05f || c>.95f) throw new IOException("Threshold");
        float[] gain=values(in,2);
        pitchGain=gain[0]; yawGain=gain[1];
        if (Math.min(pitchGain,yawGain)<.1f||Math.max(pitchGain,yawGain)>2) throw new IOException("Angle");
        ew=values(in,D*e); eb=values(in,e);
        iw=values(in,3*h*e); hw=values(in,3*h*h); ib=values(in,3*h); hb=values(in,3*h);
        pw=values(in,h*AUX); pb=values(in,AUX);
        intermediate=new float[e+h+(hasPlan?AUX:0)];
        mw=values(in,intermediate.length*OUT); mb=values(in,OUT);
        if(version==0x534d5432 && (h!=112 || e!=96 || !hasPlan))
            throw new IOException("Timing encoder mismatch");
        timing=version==0x534d5432 ? new Timing(in) : null;
        if (in.read()!=-1) throw new IOException("Trailing data");
        state=new float[h]; vector=new float[e]; logits=new float[OUT];
        inputGate=new float[3*h]; hiddenGate=new float[3*h];
        reset();
    }

    /** Call before switching streams, after a skipped capture, or on user input. */
    public void reset() {
        usingLesson=false;
        sampled=false;
        if(timing!=null) timing.clear();
        Arrays.fill(offset,0f);
        Arrays.fill(state,0f);
        Arrays.fill(held,0);
        Arrays.fill(previous,(byte)0); Arrays.fill(current,(byte)0);
        Arrays.fill(feature,0f); Arrays.fill(prediction,0f);
        Arrays.fill(logits,0f); Arrays.fill(vector,0f); Arrays.fill(intermediate,0f);
        Arrays.fill(inputGate,0f); Arrays.fill(hiddenGate,0f);
        Arrays.fill(grid,0);
        valid=false;
    }

    /** Top-down, tightly packed RGB. A cold stream always returns a neutral tick. */
    public Decision tick(byte[] rgb) {
        if (rgb==null || rgb.length!=WIDTH*HEIGHT*3) {
            reset();
            throw new IllegalArgumentException("128x72 RGB input required");
        }
        convert(rgb,current);
        return advance();
    }
    // For parity and offline latency tests with the training format.
    Decision tick420(byte[] frame) {
        Objects.checkFromIndexSize(0,current.length,frame.length);
        System.arraycopy(frame,0,current,0,current.length);
        return advance();
    }
    float[] scores() { return logits.clone(); }
    float[] forecast() { return prediction.clone(); }
    float[] features() { return feature.clone(); }

    private Decision advance() {
        sampled=false;
        boolean warm=valid;
        motion(current,warm?previous:current,feature,grid);
        byte[] swap=previous; previous=current; current=swap; valid=true;
        Decision result=predict(feature,warm);
        if (!warm) {
            Arrays.fill(held,0);
            return IDLE;
        }
        return result;
    }

    private static void convert(byte[] rgb, byte[] dst) {
        // 2 x 2 area luma and 4 x 4 chroma. BT.601 video range.
        for(int y=0;y<H;y+=2) for (int x=0;x<W;x+=2) {
            int totalR=0,totalG=0,totalB=0;
            for(int k=0;k<4;k++) {
                int xx=x+(k&1), yy=y+(k>>1);
                int p=6*(yy*WIDTH+xx);
                int r=0,g=0,b=0;
                for(int j=0;j<2;j++,p+=3*WIDTH) {
                    r+=(rgb[p]&255)+(rgb[p+3]&255);
                    g+=(rgb[p+1]&255)+(rgb[p+4]&255);
                    b+=(rgb[p+2]&255)+(rgb[p+5]&255);
                }
                dst[yy*W+xx]=(byte)(16+((66*r+129*g+25*b+512)>>10));
                totalR+=r; totalG+=g; totalB+=b;
            }
            int uv=N+(y/2)*(W/2)+x/2;
            dst[uv]=(byte)(128+((-38*totalR-74*totalG+112*totalB+2048)>>12));
            dst[uv+N/4]=(byte)(128+((112*totalR-94*totalG-18*totalB+2048)>>12));
        }
    }

    private static int sad(byte[] a,byte[] b,int p,int q) {
        int sum=0;
        for(int j=0;j<6;j++,p+=W,q+=W) {
            for(int i=0;i<8;i++)sum+=Math.abs((a[p+i]&255)-(b[q+i]&255));
        }
        return sum;
    }
    private static float offset(int a,int b,int c) {
        return Math.max(-.5f,Math.min(.5f,(a-c)*.5f/Math.max(1,a+c-2*b)));
    }
    private static void motion(byte[] a,byte[] b,float[] dest,int[] grid) {
        int cursor=0;
        float mx=0,my=0,total=0,act=0;
        for(int row=0;row<4;row++)for(int col=0;col<6;col++){
            int x=4+9*col,y=4+7*row,p=y*W+x;
            int lum=0,u=0,v=0,ex=0,ey=0;
            for(int yy=0;yy<6;yy++)for(int xx=0;xx<8;xx++){
                int k=p+yy*W+xx,c=a[k]&255;
                lum+=c;
                ex+=Math.abs(c-(a[k-1]&255));
                ey+=Math.abs(c-(a[k-W]&255));
            }
            for(int j=0;j<3;j++)for(int i=0;i<4;i++) {
                int k=N+(y/2+j)*32+x/2+i;
                u+=a[k]&255;
                v+=a[k+N/4]&255;
            }
            dest[cursor++]=(lum-48*116)/3072f;
            dest[cursor++]=(u-128*12)/360f;
            dest[cursor++]=(v-128*12)/360f;
            dest[cursor++]=(ex-480)/768f;
            dest[cursor++]=(ey-480)/768f;
            int best=100000,bx=0,by=0;
            for(int j=-4;j<=4;j++)for(int i=-4;i<=4;i++) {
                int d=sad(a,b,p,p+j*W+i);
                grid[(j+4)*9+i+4]=d;
                int cost=d+3*(i*i+j*j);
                if(cost<best){best=cost;bx=i;by=j;}
            }
            int k=40+9*by+bx;
            int curr=grid[k],zero=grid[40];
            float dx=bx,dy=by;
            if(Math.abs(bx)<4) dx+=offset(grid[k-1],curr,grid[k+1]);
            if(Math.abs(by)<4) dy+=offset(grid[k-9],curr,grid[k+9]);
            if(zero<24){dx=0;dy=0;}
            float conf=Math.max(0f,(zero-curr)/(zero+65f));
            dest[cursor++]=dx*.5f;dest[cursor++]=dy*.5f;
            dest[cursor++]=conf;
            dest[cursor++]=Math.min(3f,zero/784f);
            dest[cursor++]=Math.min(3f,curr/784f);
            mx+=dx*conf;my+=dy*conf;total+=conf;act+=zero;
        }
        dest[cursor++]=mx/(total+.5f);dest[cursor++]=my/(total+.5f);
        dest[cursor++]=total/12f;dest[cursor]=Math.min(4f,act/18000f);
    }
    private static void linear(float[] in,float[] out,float[] weights,float[] bias) {
        int index=0;
        for(int j=0;j<out.length;j++) {
            float sum=bias[j];
            for(float v:in) sum+=weights[index++]*v;
            out[j]=sum;
        }
    }
    private static float sigmoid(float x){return 1f/(1f+(float)Math.exp(-x));}
    private static float angle(float[] z,int first,float bound,float gain){
        float m=-Float.MAX_VALUE;
        for(int i=first;i<first+BINS;i++)m=Math.max(m,z[i]);
        float total=0,acc=0;
        for(int k=0;k<BINS;k++){
            float p=(float)Math.exp(z[first+k]-m);
            acc+=p*CENTER[k];
            total+=p;
        }
        return Math.max(-bound,Math.min(bound,gain*acc/total));
    }
    /**
     * A causal distribution over W x jump x {stationary, left, right}.
     * Trained on frozen embeddings. Never reads user inputs, window state
     * or the preceding player's decisions. The correction depends on the
     * network's own last proposal. All buffers are fixed size.
     */
    private static final class Timing {
        private static final int N_IN=374, N_H=64, N_OUT=40;
        private final float[] config,weight,mean,inv,aw,ab,bw,bb,cw,cb;
        private final float[] previous=new float[112], input=new float[N_IN];
        private final float[] a=new float[N_H], b=new float[N_H], out=new float[N_OUT];
        private final float[] utility=new float[8];
        private final boolean[] prior=new boolean[4];
        private final float[] tilt=new float[4];
        private boolean personal;
        private float walk,jump;

        Timing(DataInputStream in) throws IOException {
            if(in.readInt()!=0x4a544d31 || in.readInt()!=N_IN || in.readInt()!=N_H ||
                    in.readInt()!=N_OUT || in.readInt()!=12) throw new IOException("Timing dimensions");
            config=values(in,12);
            for(int i=0;i<12;i++) {
                if(config[i]<0 || config[i]>(i<3 || i==6 ? 1f : 3f)) throw new IOException("Timing range");
            }
            weight=values(in,4);
            for(int j=0;j<4;j++) {
                if(weight[j]<=0) throw new IOException("Timing frequency");
                weight[j]=(float)Math.log(weight[j]);
            }
            mean=values(in,N_IN);
            inv=values(in,N_IN);
            for(float s:inv) if(s<=0) throw new IOException("Timing scale");
            aw=values(in,N_IN*N_H); ab=values(in,N_H);
            bw=values(in,N_H*N_H); bb=values(in,N_H);
            cw=values(in,N_H*N_OUT); cb=values(in,N_OUT);
        }

        // A single local update over motion classes {idle, jump, W, W+jump}.
        // Relative left/right odds within each class are preserved.
        void personalize(float forward,float leap) {
            personal=true;
            tilt[0]=1f;
            tilt[1]=(float)Math.exp(leap);
            tilt[2]=(float)Math.exp(forward);
            tilt[3]=(float)Math.exp(forward+leap);
        }

        void clear() {
            personal=false;
            walk=jump=0f;
            Arrays.fill(tilt,0f);
            Arrays.fill(previous,0);
            Arrays.fill(input,0);
            Arrays.fill(a,0); Arrays.fill(b,0); Arrays.fill(out,0);
            Arrays.fill(utility,0);
            Arrays.fill(prior,false);
        }

        private static void silu(float[] z) {
            for(int i=0;i<z.length;i++) z[i]*=sigmoid(z[i]);
        }

        private void normalize(int start) {
            float top=out[start];
            for(int i=start+1;i<start+12;i++) top=Math.max(top,out[i]);
            float total=0;
            for(int i=start;i<start+12;i++) {
                out[i]=(float)Math.exp(out[i]-top);
                total+=out[i];
            }
            for(int i=start;i<start+12;i++) out[i]/=total;
        }

        int decide(Controller c,boolean warm) {
            // The encoder, GRU, motor logits and plan share one instant.
            // Only the recurrent difference depends on the previous frame.
            System.arraycopy(c.vector,0,input,0,96);
            System.arraycopy(c.state,0,input,96,112);
            System.arraycopy(c.logits,0,input,208,39);
            System.arraycopy(c.prediction,0,input,247,11);
            System.arraycopy(c.feature,240,input,258,4);
            for(int i=0;i<112;i++) {
                input[262+i]=warm?c.state[i]-previous[i]:0;
                previous[i]=c.state[i];
            }
            if(!warm) return 0;
            for(int i=0;i<N_IN;i++) {
                input[i]=Math.max(-8f,Math.min(8f,(input[i]-mean[i])*inv[i]));
            }
            linear(input,a,aw,ab); silu(a);
            linear(a,b,bw,bb); silu(b);
            linear(b,out,cw,cb);
            // out[0..11] estimated the previous action at training time.
            normalize(12);
            if(config[6]>0) normalize(24);
            Arrays.fill(utility,0);
            float idle=0;
            if (personal) {
                float mass=0;
                for (int i=0;i<12;i++) {
                    float p=out[12+i]+config[6]*(out[24+i]-out[12+i]);
                    mass+=out[12+i]=p*tilt[i/3];
                }
                for (int i=0;i<12;i++) out[12+i]/=mass;
            }
            for(int i=0;i<12;i++) {
                float p=personal ? out[12+i] : out[12+i]+config[6]*(out[24+i]-out[12+i]);
                boolean walk=i>=6, jump=(i/3)%2==1;
                if(i==0) idle=config[5]*p;
                if(walk) utility[0]+=p;
                if(jump) utility[1]+=p;
                int side=i%3;
                if(side!=0) {
                    utility[side+1]+=p;
                    if(walk) utility[side+3]+=p;
                    if(walk && jump) utility[side+5]+=p;
                }
            }
            walk=utility[0];
            jump=utility[1];
            for(int i=0;i<4;i++) {
                float onset=sigmoid(out[36+i]-weight[i]);
                float center=i==0?.022f:i==1?.012f:.075f;
                utility[i]+=config[7]*onset;
                if(!prior[i]) utility[i]+=config[i<2?9:10]*(onset-config[11]*center);
                utility[i]-=config[Math.min(i,2)];
            }
            utility[0]*=config[8];
            utility[1]*=config[8]*1.35f;
            for(int i=4;i<8;i++) utility[i]=(utility[i]-(i<6?.275f:.22f))*config[i<6?3:4];
            float best=idle;
            int action=0;
            for(int i=1;i<12;i++) {
                int side=i%3;
                boolean walk=i>=6,jump=i/3%2==1;
                float score=(walk?utility[0]:0f)+(jump?utility[1]:0f);
                if(side!=0) {
                    score+=utility[side+1];
                    if(walk) score+=utility[side+3];
                    if(walk && jump) score+=utility[side+5];
                }
                if(score>best) { best=score; action=i; }
            }
            return action;
        }

        float observe(int[] held,int side,float yaw,boolean warm) {
            if(!warm) return 0;
            prior[0]=held[0]!=0; prior[1]=held[4]!=0;
            prior[2]=side==1; prior[3]=side==2;
            if(side==1) return Math.min(-.751f,yaw);
            if(side==2) return Math.max(.751f,yaw);
            return Math.max(-.749f,Math.min(.749f,yaw));
        }
    }

    private Decision predict(float[] x,boolean warm) {
        linear(x,vector,ew,eb);
        for(int i=0;i<e;i++)vector[i]=Math.max(0f,vector[i]);
        linear(vector,inputGate,iw,ib);
        linear(state,hiddenGate,hw,hb);
        for(int i=0;i<h;i++) {
            float r=sigmoid(inputGate[i]+hiddenGate[i]);
            float z=sigmoid(inputGate[i+h]+hiddenGate[i+h]);
            float n=(float)Math.tanh(inputGate[i+2*h]+r*hiddenGate[i+2*h]);
            state[i]=n+z*(state[i]-n);
        }
        linear(state,prediction,pw,pb);
        System.arraycopy(vector,0,intermediate,0,e);
        System.arraycopy(state,0,intermediate,e,h);
        if(hasPlan)for(int i=0;i<AUX;i++)intermediate[h+e+i]=(float)Math.tanh(prediction[i]);
        linear(intermediate,logits,mw,mb);
        // Never bind attack/use or invent a click. Motion and camera only.
        for(int i=0;i<7;i++)held[i]=sigmoid(logits[i]+offset[i])>=cut[i]?1:0;
        float yaw=angle(logits,KEYS+BINS,14f,yawGain);
        if(timing!=null) {
            int action=timing.decide(this,warm);
            held[0]=action>=6?1:0;
            held[4]=action/3%2;
            if(held[0]+held[1]==2)held[Math.max(.651f,sigmoid(logits[0]))>=sigmoid(logits[1]+offset[1])?1:0]=0;
            yaw=timing.observe(held,action%3,yaw,warm);
        } else {
            // Older policies retain their seven independent key corrections.
            if(held[0]+held[1]==2)held[logits[0]+offset[0]>=logits[1]+offset[1]?1:0]=0;
        }
        if(held[2]+held[3]==2)held[logits[2]+offset[2]>=logits[3]+offset[3]?3:2]=0;
        boolean sprint=held[5]!=0&&held[0]!=0&&held[6]==0;
        return new Decision(held[0]!=0,held[1]!=0,held[2]!=0,held[3]!=0,held[4]!=0,
            sprint,held[6]!=0,angle(logits,KEYS,9f,pitchGain),yaw);
    }
}
