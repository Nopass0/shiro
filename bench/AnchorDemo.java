package dev.shiro.motion;

import java.awt.*;
import java.awt.image.BufferedImage;
import java.awt.event.KeyEvent;
import javax.imageio.ImageIO;
import java.io.*;
import javax.swing.*;
import static dev.shiro.motion.Survey.*;

public final class AnchorDemo {
    static void draw(Lab lab,BufferedImage image) {
        var g=image.createGraphics();
        try{lab.draw(g);}finally{g.dispose();}
    }
    static void reel(int map,int rate,int event,int gain,OutputStream out) throws IOException {
        var lab=new Lab();
        lab.reset(map,rate,event,gain);
        var b=new BufferedImage(Lab.WIDTH,Lab.HEIGHT,BufferedImage.TYPE_INT_RGB);
        var row=new int[Lab.WIDTH];var line=new byte[Lab.WIDTH*3];
        for(int i=0;i<TICKS;i++) {
            draw(lab,b);
            for(int y=0;y<Lab.HEIGHT;y++) {
                b.getRGB(0,y,Lab.WIDTH,1,row,0,Lab.WIDTH);
                int k=0;
                for(int rgb:row) {
                    line[k++]=(byte)(rgb>>>16);line[k++]=(byte)(rgb>>>8);line[k++]=(byte)rgb;
                }
                out.write(line);
            }
            lab.singleTick();
        }
        lab.clearAll();
    }
    public static void main(String[] args) throws Exception {
        if(args.length==1 && args[0].equals("windows")) {
            Lab.main(new String[0]);
            SwingUtilities.invokeAndWait(()->{
                try{
                    Window main=java.util.Arrays.stream(Window.getWindows()).filter(Window::isShowing).findFirst().orElseThrow();
                    var lab=(Lab)((JFrame)main).getContentPane();
                    lab.reset(3_700_000,0,0,0);
                    for(int i=0;i<24;i++)lab.singleTick();
                    var b=new BufferedImage(lab.getWidth(),lab.getHeight(),BufferedImage.TYPE_INT_RGB);
                    var g=b.createGraphics();
                    try{lab.paint(g);}finally{g.dispose();}
                    ImageIO.write(b,"png",new File("window.png"));
                    lab.command(KeyEvent.VK_BACK_SPACE);
                    if(!lab.stopped())throw new IllegalStateException("Manual stop");
                    main.dispose();
                }catch(IOException error){throw new IllegalStateException(error);}
            });
            return;
        }
        try(var out=new BufferedOutputStream(System.out)) {
            for(int i=0;i<args.length;i+=4)
                reel(Integer.parseInt(args[i]),Integer.parseInt(args[i+1]),
                     Integer.parseInt(args[i+2]),Integer.parseInt(args[i+3]),out);
        }
    }
}
