package dev.shiro.motion;

import java.awt.*;
import java.awt.event.*;
import java.awt.image.BufferedImage;
import java.io.*;
import java.util.Locale;
import javax.swing.*;
import static dev.shiro.motion.Anchor.*;
import static dev.shiro.motion.Survey.*;
import dev.shiro.motion.Survey.Event;

/**
 * No game required. Both images are generated locally. The driven camera moves
 * in a virtual room following RGB, never the analytic reference marker.
 */
public final class Lab extends JPanel {
    static final int WIDTH=1280,HEIGHT=792;
    static final Color BG=rgb(0x0d121c),PANEL=rgb(0x161e2d),GHOST=rgb(0x9dadc3);
    static final Color COLOR=rgb(0x5ee0b6),TEXT=rgb(0xecf2fc),WARN=rgb(0xf2ad68);
    static final Color PURE=rgb(0xffffff),RED=rgb(0xff8984);
    static Color rgb(int color){ return new Color(color); }
    private static final String[] RATES={"20 Гц","10 Гц","5 Гц","5–20 Гц","4 Гц"};
    private static final String[] SCENES={"Прогулка","Преграда","Две копии","Стоп","Застывший кадр","Пустая стена"};
    private static final String[] LABELS={"Подготовка","Веду метку","Жду кадр","Не уверена","Кадр устарел","Остановлено","Финиш"};
    private final BufferedImage plate=new BufferedImage(128,72,BufferedImage.TYPE_INT_RGB);
    private final Anchor left=Anchor.load(),right=Anchor.load();
    private final double[] one=new double[TICKS],two=new double[TICKS];
    private final int[] sent=new int[TICKS];
    private static final double[] GAINS={1,.65,1.35};
    int seed,rate,event,gain;
    private Survey raw,servo;
    private boolean pause,silent;
    private long before;
    private double elapsed;
    private static final int BASE=3_700_000;

    public Lab() {
        setPreferredSize(new Dimension(WIDTH,HEIGHT));
        setBackground(BG);
        reset(BASE,0,0,0);
    }
    void reset(int map,int hz,int problem,int index) {
        seed=map;rate=hz;event=problem;gain=index;
        var s=new Studio(map,true);
        raw=new Survey(s,left,GAPS[rate],GAINS[gain],Mode.OFF,Event.values()[event]);
        servo=new Survey(s,right,GAPS[rate],GAINS[gain],Mode.LEARNED,Event.values()[event]);
        pause=false;silent=false;elapsed=0;before=0;
        advance();
    }
    void clearAll(){
        pause=true;silent=true;
        servo.stop(State.MANUAL);
        repaint();
    }
    private void advance() {
        if(silent || pause || servo.tick>=TICKS-1)return;
        raw.tick();servo.tick();
        int t=servo.tick;
        one[t]=raw.error;two[t]=servo.error;sent[t]=servo.lastFired==t?1:0;
        if(t==TICKS-1){
            boolean reached=servo.state==State.FOLLOW || servo.state==State.WAIT;
            if(reached) servo.stop(State.END);
            pause=true;
        }
    }
    void singleTick() { advance(); }
    boolean stopped() { return silent && servo.state==State.MANUAL && servo.anchor.cleared(); }
    void command(int key){
        switch(key) {
            case KeyEvent.VK_SPACE -> {
                if(silent||servo.tick>=TICKS-1) reset(seed,rate,event,gain);
                else {pause=!pause;before=0;}
            }
            case KeyEvent.VK_BACK_SPACE -> clearAll();
            case KeyEvent.VK_R -> reset(seed,rate,event,gain);
            case KeyEvent.VK_N -> reset(seed+1,rate,event,gain);
            case KeyEvent.VK_G -> reset(seed,rate,event,(gain+1)%GAINS.length);
            case KeyEvent.VK_T -> reset(seed,(rate+1)%GAPS.length,event,gain);
            case KeyEvent.VK_E -> reset(seed,rate,(event+1)%Event.values().length,gain);
            case KeyEvent.VK_RIGHT -> {
                if(!silent){pause=false;advance();pause=true;before=0;}
            }
            default -> {}
        }
        repaint();
    }
    void pulse() {
        if(silent||pause)return;
        long now=System.nanoTime();
        if(before!=0) {
            long d=now-before;
            if(d<0 || d>350_000_000L){clearAll();return;}
            elapsed+=d*1e-9;
        }
        before=now;
        if(elapsed>=.05) {advance();elapsed%=.05;repaint();}
    }

    private static void txt(Graphics2D g,int x,int y,String s,int size,Color c,boolean bold) {
        g.setFont(new Font(Font.SANS_SERIF,bold?Font.BOLD:Font.PLAIN,size));
        g.setColor(c);
        g.drawString(s,x,y);
    }
    private static void rect(Graphics2D g,int x,int y,int width,int height,int r,Color color) {
        g.setColor(color);g.fillRoundRect(x,y,width,height,r,r);
    }
    private static String num(double value) {
        return String.format(Locale.ROOT,"%.1f",value).replace('.',',');
    }
    private void scene(Graphics2D g,int x,Survey r,boolean control) {
        int y=162;
        rect(g,x,111,594,437,22,PANEL);
        Color c=control?COLOR:WARN;
        txt(g,x+17,143,control?"Ши́ро  ·  По пикселям":"Без поправки",21,c,true);
        txt(g,x+459,143,num(r.error)+" px",19,TEXT,true);
        for(int j=0,k=0;j<H;j++)for(int i=0;i<W;i++) {
            int v=((r.rgb[k++]&255)<<16)|((r.rgb[k++]&255)<<8)|(r.rgb[k++]&255);
            plate.setRGB(i,j,v);
        }
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(plate,x+9,y,576,324,null);
        int cx=x+297,cy=y+162;
        boolean visible=(event==0 || event==3 || r.tick<20) && r.event!=Event.BLANK;
        Shape old=g.getClip();
        g.clipRect(x+9,y,576,324);
        for(int j=0;j<2;j++) {
            if(visible) {
                int a=cx+(int)Math.round(r.px*4.5),b=cy+(int)Math.round(r.py*4.5);
                g.setColor(j==0?BG:WARN);g.setStroke(new BasicStroke(j==0?6:3));
                g.drawOval(a-18,b-18,36,36);
            }
            g.setColor(j==0?BG:PURE);g.setStroke(new BasicStroke(j==0?5:2));
            for(int sign:new int[]{-1,1}) {
                g.drawLine(cx+sign*5,cy,cx+sign*11,cy);
                g.drawLine(cx,cy+sign*5,cx,cy+sign*11);
            }
            if(control && r.state==State.FOLLOW) {
                int a=cx+(int)Math.round(4.5*r.x),b=cy+(int)Math.round(4.5*r.y);
                g.setColor(j==0?BG:COLOR);g.setStroke(new BasicStroke(j==0?6:3));
                g.drawRoundRect(a-11,b-11,22,22,5,5);
            }
        }
        g.setClip(old);
        if(control) {
            boolean tracing=r.state==State.FOLLOW;
            txt(g,x+17,523,LABELS[r.state.ordinal()],18,tracing?COLOR:r.state==State.WAIT?GHOST:RED,true);
            String symbol=tracing?(num(r.x)+" / "+num(r.y)+" px"):"нет команды";
            txt(g,x+215,523,symbol,16,TEXT,false);
            txt(g,x+432,523,"Повороты  "+r.commands,16,TEXT,false);
        } else {
            txt(g,x+17,523,"Одинаковые шаги и внешние повороты",16,GHOST,false);
        }
    }
    private static double average(double[] z,int n){
        double s=0;for(int i=0;i<n;i++)s+=z[i];
        return s/n;
    }
    private void path(Graphics2D g,double[] data,Color c) {
        g.setColor(c);g.setStroke(new BasicStroke(2.8f,BasicStroke.CAP_ROUND,BasicStroke.JOIN_ROUND));
        for(int j=1;j<=servo.tick;j++){
            int x=56+(j-1)*11;
            int a=(int)Math.min(95,5*data[j-1]),b=(int)Math.min(95,5*data[j]);
            g.drawLine(x,690-a,x+11,690-b);
        }
    }
    void draw(Graphics2D g) {
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING,RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.setColor(BG);g.fillRect(0,0,WIDTH,HEIGHT);
        txt(g,39,47,"Метка",33,TEXT,true);
        txt(g,173,45,"Локальная 3D-сцена  /  RGB 128 × 72",19,GHOST,false);
        String status=silent?"Стоп":servo.tick>=TICKS-1?"Конец":pause?"Пауза":"Идёт";
        txt(g,995,46,status+"   "+(servo.tick+1)+" / 80",19,TEXT,true);
        txt(g,40,82,"Карта "+seed+"     "+SCENES[event]+"     "+RATES[rate]+"     Отклик ×"+Double.toString(GAINS[gain]).replace('.',','),17,GHOST,false);
        txt(g,670,82,"○   Разметка для проверки",16,WARN,false);
        txt(g,949,82,"□   Оценка Ши́ро",16,COLOR,false);
        scene(g,36,raw,false);scene(g,650,servo,true);
        rect(g,36,564,1208,153,23,PANEL);
        txt(g,55,591,"Расстояние от центра  /  пиксели исходного кадра",16,TEXT,true);
        g.setStroke(new BasicStroke(1));g.setColor(rgb(0x354559));
        for(int y=610;y<=690;y+=40)g.drawLine(56,y,925,y);
        for(int i=0;i<=servo.tick;i++)if(sent[i]>0) {
            g.setColor(COLOR);g.fillRect(55+i*11,697,5,7);
        }
        path(g,one,WARN);path(g,two,COLOR);
        txt(g,981,597,"Средняя ошибка",16,GHOST,false);
        txt(g,981,639,num(average(one,servo.tick+1))+" px",28,WARN,true);
        txt(g,981,686,num(average(two,servo.tick+1))+" px",28,COLOR,true);
        txt(g,40,746,"Пробел   пауза       →   шаг       R   заново       N   карта       E   событие       T   частота       G   отклик",17,TEXT,false);
        txt(g,40,775,"Backspace   остановить        Esc   закрыть        Зелёные штрихи внизу обозначают повороты.",16,GHOST,false);
    }
    @Override public void paintComponent(Graphics source) {
        super.paintComponent(source);
        var g=(Graphics2D)source.create();
        try{
            double ratio=Math.min(getWidth()/(double)WIDTH,getHeight()/(double)HEIGHT);
            g.translate((getWidth()-ratio*WIDTH)/2,(getHeight()-ratio*HEIGHT)/2);
            g.scale(ratio,ratio);
            draw(g);
        }finally{g.dispose();}
    }
    public static void main(String[] args) throws Exception {
        if(args.length!=0)throw new IllegalArgumentException("No arguments required");
        SwingUtilities.invokeAndWait(()->{
            var lab=new Lab();
            var window=new JFrame("Ши́ро  ·  Метка");
            window.setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);
            window.setContentPane(lab);window.pack();
            Dimension screen=Toolkit.getDefaultToolkit().getScreenSize();
            double ratio=Math.min(1,Math.min(.95*screen.width/window.getWidth(),.88*screen.height/window.getHeight()));
            window.setSize((int)(window.getWidth()*ratio),(int)(window.getHeight()*ratio));
            var timer=new Timer(16,e->lab.pulse());
            timer.setCoalesce(true);
            window.addKeyListener(new KeyAdapter(){
                @Override public void keyPressed(KeyEvent e){
                    if(e.getKeyCode()==KeyEvent.VK_ESCAPE)window.dispose();
                    else lab.command(e.getKeyCode());
                }
            });
            var listener=new WindowAdapter(){
                @Override public void windowLostFocus(WindowEvent e){lab.pause=true;lab.before=0;lab.repaint();}
                @Override public void windowClosed(WindowEvent e){timer.stop();lab.clearAll();}
            };
            window.addWindowFocusListener(listener);window.addWindowListener(listener);
            window.setLocationRelativeTo(null);window.setVisible(true);
            timer.start();
        });
    }
}
