package dev.shiro.motion;

import java.util.Arrays;

/** Streaming pair descriptor. No retained RGB, tick clock, world state or UI geometry. */
final class Delta {
    static final int W=128,H=72,BYTES=W*H*3;
    private static final int[] CUTS={0,2,6,16};
    static final int SIZE=12*CUTS.length+12;
    private final int[][] rows=new int[4][H],columns=new int[4][W],tiles=new int[4][144];
    private final int[] counts=new int[4];
    final float[] x=new float[SIZE];

    void clear() {
        for(int k=0;k<4;k++){
            Arrays.fill(rows[k],0);
            Arrays.fill(columns[k],0);
            Arrays.fill(tiles[k],0);
        }
        Arrays.fill(counts,0);
        Arrays.fill(x,0);
    }

    boolean compare(byte[] a,byte[] b) {
        if (a.length!=BYTES||b.length!=BYTES) throw new IllegalArgumentException("RGB size");
        clear();
        int sum=0,squares=0,gray=0,zero=0,one=0,two=0,three=0,four=0;
        int peak=0,border=0,bright=0,inside=0;
        for (int y=0,i=0;y<H;y++) {
            for(int j=0;j<W;j++,i+=3) {
                int r=(a[i]&255)-(b[i]&255);
                int g=(a[i+1]&255)-(b[i+1]&255);
                int u=(a[i+2]&255)-(b[i+2]&255);
                int d=Math.max(Math.abs(r),Math.max(Math.abs(g),Math.abs(u)));
                if(d==0)continue;
                sum+=d;squares+=d*d;
                if(d>peak)peak=d;
                if(r==g&&g==u)gray++;
                if(r==0||g==0||u==0)zero++;
                if(d==1)one++;
                if(d==2)two++;
                if(d==3)three++;
                if(d==4)four++;
                if(y<12||y>=60||j<10||j>=118)border++;
                if(r+g+u>0)bright++;
                if(d>2&&y>=12&&y<60&&j>=10&&j<118)inside++;
                int tile=(y>>3)*16+(j>>3);
                for(int k=0;k<4&&d>CUTS[k];k++){
                    rows[k][y]++;columns[k][j]++;tiles[k][tile]++;counts[k]++;
                }
            }
        }
        if(counts[0]==0)return false;
        int idx=0;
        for(int k=0;k<4;k++){
            int n=Math.max(1,counts[k]),top=0,bottom=0;
            int low=H,high=-1,left=W,right=-1;
            int nr=0,nc=0,nt=0,n8=0,n32=0;
            for(int i=0;i<H;i++)if(rows[k][i]!=0){
                nr++;low=Math.min(low,i);high=i;top=Math.max(top,rows[k][i]);
            }
            for(int i=0;i<W;i++)if(columns[k][i]!=0){
                nc++;left=Math.min(left,i);right=i;bottom=Math.max(bottom,columns[k][i]);
            }
            for(int amount:tiles[k]) {
                if(amount>0)nt++;
                if(amount>=8)n8++;
                if(amount>=32)n32++;
            }
            int h=Math.max(0,high-low+1),w=Math.max(0,right-left+1);
            x[idx++]=(float)Math.log1p(counts[k]);
            x[idx++]=nr/(float)H;
            x[idx++]=nc/(float)W;
            x[idx++]=nt/144f;
            x[idx++]=n8/144f;
            x[idx++]=n32/144f;
            x[idx++]=h/(float)H;
            x[idx++]=w/(float)W;
            x[idx++]=top/(float)n;
            x[idx++]=bottom/(float)n;
            x[idx++]=counts[k]/(float)Math.max(1,h*w);
            x[idx++]=h>0 ? (low+high+1)/(2f*H) : 0;
        }
        float n=counts[0];
        x[idx++]=sum/(255f*n);
        x[idx++]=(float)Math.sqrt(squares/n)/255f;
        x[idx++]=gray/n;
        x[idx++]=zero/n;
        x[idx++]=one/n;
        x[idx++]=two/n;
        x[idx++]=three/n;
        x[idx++]=four/n;
        x[idx++]=peak/255f;
        x[idx++]=border/n;
        x[idx++]=bright/n;
        x[idx]=inside/n;
        return true;
    }
}
