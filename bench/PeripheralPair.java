package dev.shiro.motion;

import java.io.*;
import static dev.shiro.motion.Anchor.N;

final class PeripheralPair {
    public static void main(String[] args)throws Exception {
        var input=new BufferedInputStream(System.in);
        var output=new DataOutputStream(new BufferedOutputStream(System.out));
        var cur=new byte[N];var prev=new byte[N];var model=Anchor.load();
        if(input.readNBytes(prev,0,N)!=N)throw new EOFException();
        while(true){
            int n=input.readNBytes(cur,0,N);
            if(n==0)break;
            if(n!=N)throw new EOFException();
            GlanceReplay.pair(model,prev,cur,output);
            output.flush();
            var temp=prev;prev=cur;cur=temp;
        }
        model.clear();
    }
}
