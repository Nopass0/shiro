"""Present one unmodified series of screenshots with the logged click positions."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def render(path, dest, index=0):
    data = json.loads((path / "result.json").read_bytes())
    row = data["scenarios"][index]
    stats = data["summary"]
    n = min(5, len(row["steps"]))
    w = 500
    canvas = Image.new("RGB", (58 + n * w, 720), "#eff4f7")
    painter = ImageDraw.Draw(canvas)
    ink = "#102d44"
    accent = "#087363" if row["ok"] else "#ad4520"

    def text(x, y, msg, size=23, color=ink, bold=False):
        suffix = "-Bold" if bold else ""
        font = ImageFont.truetype("DejaVuSans" + suffix + ".ttf", size)
        painter.text((x, y), msg, fill=color, font=font, anchor="lt")
    painter.rectangle((0, 0, canvas.width, 140), ink)
    text(40, 26, f"ШИ́РО     /     WIN32     /     {data['build']}     /     ЗАДАНИЕ {row['case']+1}", 20, "#9fead9", True)
    text(40, 69, row["command"], 29, "#ffffff", True)
    for j, step in enumerate(row["steps"][:n]):
        x = 40 + w*j
        image = Image.open(path / step["frame"]).convert("RGB")
        image = image.crop((0, 0, min(image.width, w-24), image.height))
        ratio = min(1., 376/image.height)
        image = image.resize((round(image.width*ratio),round(image.height*ratio)),Image.Resampling.LANCZOS)
        canvas.paste(image,(x,212))
        label = {"stalled": "Остановка", "done": "Проверено", "complete": "Проверено"}.get(step["state"],step["state"])
        if step["state"] == "click":
            label = f"Нажать «{step['label']}»"
            px = x + ratio*step["x"]
            py = 212 + ratio*step["y"]
            painter.ellipse((px-15,py-15,px+15,py+15),outline="#ef6d25",width=3)
        text(x,167,f"{j+1}   {label}",22,ink,True)
        text(x,601,f"Распознано отметок     {step['checked']}     ·     {step['ms']:.1f} мс",20,accent,True)
    msg = f"Завершено заданий с выбором   {stats['positive_exact']} из {stats['positive']}    ·    Нажатий по лишним строкам   {stats['wrong']}    ·    Кадры до клика, круг добавлен по журналу"
    text(40,662,msg,19)
    canvas.save(dest)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--index",type=int,default=0)
    a=p.parse_args()
    render(a.source,a.dest,a.index)
