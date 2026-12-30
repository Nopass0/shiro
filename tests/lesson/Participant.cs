// Synthetic, offline WinForms fixture. It never reads input files or the
// clipboard. Only the independent judge reads the trace. The model cannot.
using System;
using System.Drawing;
using System.IO;
using System.Text;
using System.Windows.Forms;
using System.Runtime.InteropServices;

sealed class Participant : Form {
    [DllImport("user32.dll")] static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] static extern IntPtr SendMessage(IntPtr h, uint msg, IntPtr w, IntPtr l);
    readonly TextBox[] fields = new TextBox[3];
    readonly Label[] cards = new Label[3];
    int clicks = 0;
    readonly int trial;
    readonly string[] names = {"Имя", "Город", "Подпись"};
    static Color ColorOf(string value) { return ColorTranslator.FromHtml("#" + value); }
    static Font FontOf(float size, bool strong) {
        return new Font("Segoe UI", size, strong ? FontStyle.Bold : FontStyle.Regular, GraphicsUnit.Point);
    }
    Label label(Control parent, string text, int x, int y, int w, int h, string color, float size, bool bold) {
        var l = new Label();
        l.Text = text;
        l.AutoSize = false;
        l.SetBounds(x, y, w, h);
        l.Font = FontOf(size, bold);
        l.ForeColor = ColorOf(color);
        l.BackColor = Color.Transparent;
        l.TextAlign = ContentAlignment.MiddleLeft;
        parent.Controls.Add(l);
        return l;
    }
    void record() {
        string line = clicks.ToString();
        foreach (var f in fields) line += "|" + f.Text;
        File.WriteAllText("judge-" + trial + ".txt",line,new UTF8Encoding(false));
    }
    void createField(int slot, int row) {
        int y = 116 + row * 101;
        var p = new Panel();
        p.BackColor = ColorOf("182638");
        p.SetBounds(24, y, 642, 88);
        Controls.Add(p);
        cards[slot] = label(p, names[slot], 22, 17, 195, 54, "D4DDEE", 15, true);
        var f = fields[slot] = new TextBox();
        f.Name = "Box" + row;
        f.AccessibleName = names[slot];
        f.Font = FontOf(16, false);
        f.BorderStyle = BorderStyle.FixedSingle;
        f.SetBounds(203, 25, 409, 42);
        f.BackColor = ColorOf("F0F4FA");
        f.ForeColor = ColorOf("162239");
        p.Controls.Add(f);
        f.GotFocus += delegate {
            p.BackColor = ColorOf("154A50");
            cards[slot].ForeColor = ColorOf("77F4D8");
        };
        f.LostFocus += delegate {
            p.BackColor = ColorOf("182638");
            cards[slot].ForeColor = ColorOf("D4DDEE");
        };
        f.MouseUp += delegate {
            ++clicks;
            if (trial == 3 && slot == 0) fields[1].Focus();
            record();
        };
        f.TextChanged += delegate { record(); };
    }
    Participant(int run) {
        trial = run;
        Text = "Практикум · карточка участника " + trial;
        StartPosition = FormStartPosition.CenterScreen;
        FormBorderStyle = FormBorderStyle.FixedSingle;
        MaximizeBox = false;
        MinimizeBox = false;
        AutoScaleMode = AutoScaleMode.None;
        TopMost = true;
        ClientSize = new Size(690, 478);
        BackColor = ColorOf("0D1623");
        label(this, "КАРТОТЕКА     /     УЧАСТНИКИ", 25, 15, 430, 28, "78EAD0", 10, true);
        label(this, "Новая карточка", 24, 42, 470, 56, "F2F6FE", 22, true);
        var start = new Button();
        start.SetBounds(515, 41, 150, 42);
        start.Text = "К списку";
        start.FlatStyle = FlatStyle.Flat;
        start.ForeColor = ColorOf("ABC2DC");
        start.Font = FontOf(11, true);
        start.TabIndex = 0;
        Controls.Add(start);
        int[][] orders = {
            new int[]{0,1,2}, new int[]{1,2,0}, new int[]{2,0,1},
            new int[]{2,1,0}, new int[]{0,2,1}, new int[]{1,0,2}
        };
        for (int i = 0; i < 3; i++) createField(orders[trial][i], i);
        if (trial == 4) fields[0].Text = "Другое значение";
        if (trial == 5) fields[0].MaxLength = 2;
        label(this, "Учебная форма     •     Данные остаются в этом окне", 26, 423, 622, 32,
            "9DB3CA", 11, false);
        Shown += delegate {
            // EM_SETMARGINS keeps large glyphs off the left PrintWindow edge.
            foreach (var f in fields) SendMessage(f.Handle, 0x00D3, (IntPtr)3, (IntPtr)0x000C000C);
            Activate(); start.Focus(); record();
        };
        var timer = new Timer { Interval = 40000 };
        timer.Tick += delegate { Close(); };
        timer.Start();
    }
    [STAThread] static void Main(string[] args) {
        SetProcessDPIAware();
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new Participant(int.Parse(args[0])));
    }
}
