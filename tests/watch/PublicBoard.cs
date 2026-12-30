// Standalone Windows Forms fixture. The assistant has access only to PrintWindow.
// Judge coordinates and click counts are available exclusively to the test harness.
using System;
using System.Drawing;
using System.Windows.Forms;
using System.IO;
using System.Text;
using System.Runtime.InteropServices;

sealed class PublicBoard : Form {
    [DllImport("user32.dll")]
    static extern bool SetProcessDPIAware();

    static readonly string[] labels = {
        "История версий", "Общий доступ", "Корзина",
        "Тема письма", "Сумма заказа", "Условия оплаты",
        "Настройки почты", "Таблицы", "Каталог",
        "Коробка", "Заявки", "Сумма налога",
        "Выписка", "Заявка", "Выписка"
    };
    readonly Button[] rows = new Button[15];
    int clicks;
    void Record() {
        var sb = new StringBuilder();
        sb.AppendLine(clicks.ToString());
        foreach (var b in rows) {
            var area = b.Bounds;
            sb.AppendFormat("{0} {1} {2} {3}\n", area.Left, area.Top, area.Right, area.Bottom);
        }
        File.WriteAllText("judge.txt", sb.ToString(), new UTF8Encoding(false));
    }
    PublicBoard() {
        Text = "Макет • Рабочее пространство";
        AutoScaleMode = AutoScaleMode.None;
        MaximizeBox = MinimizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        FormBorderStyle = FormBorderStyle.FixedSingle;
        ClientSize = new Size(874, 498);
        BackColor = Color.FromArgb(235, 240, 248);
        TopMost = true;
        var heading = new Label();
        heading.Text = "Мой кабинет";
        heading.ForeColor = Color.FromArgb(38, 57, 84);
        heading.Font = new Font("Segoe UI", 17F, FontStyle.Bold, GraphicsUnit.Point);
        heading.SetBounds(19, 19, 380, 45);
        Controls.Add(heading);
        for(int i=0; i<15; ++i) {
            var b = new Button();
            b.SetBounds(16 + i%3*283, 72 + i/3*83, 274, 72);
            b.Text = labels[i];
            b.Font = new Font("Segoe UI", 14F, FontStyle.Regular, GraphicsUnit.Point);
            b.BackColor = Color.White;
            b.ForeColor = Color.FromArgb(29, 46, 71);
            b.FlatStyle = FlatStyle.Flat;
            b.FlatAppearance.BorderSize = 1;
            b.FlatAppearance.BorderColor = Color.FromArgb(208, 216, 228);
            b.TabStop = false;
            b.Click += delegate { ++clicks; Record(); };
            rows[i] = b;
            Controls.Add(b);
        }
        Shown += delegate { Activate(); Record(); };
        Timer timer = new Timer();
        timer.Interval = 180000;
        timer.Tick += delegate { Close(); };
        timer.Start();
    }
    [STAThread] static void Main() {
        SetProcessDPIAware();
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new PublicBoard());
    }
}
