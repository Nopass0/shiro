"""An isolated rendering variant. The earlier plane-course replay stays byte-identical."""

from pathlib import Path

from bench.motion_course import SOURCE, sha

HERE = Path(__file__).resolve().parent
FROZEN = "1d7aaa881123adf8f6517c6823ba562a67ebf9f001825919dfba0ce467077723"
DERIVED = "eaaeacc6aaa9f0571c9be94fa9107c0f655ba0169a9214eb9f375780cbe0eb86"


def scenario(root: Path) -> Path:
    if sha(SOURCE) != FROZEN:
        raise ValueError("Review changes to the original exercise")
    source = SOURCE.read_text("utf8")
    for old, new in [
        (
            "        Layout(int seed) {",
            """        Layout(int seed) {this(seed,false);}
        Layout(int seed,boolean blocks) {""",
        ),
        (
            "            finish=z+1.15;",
            """            if(blocks)for(int j=0;j<gates.length;j++) {
                Gate g=gates[j];
                gates[j]=new Gate(Math.max(-2,Math.min(2,Math.round(g.x()))),Math.round(g.z()),1.5);
            }
            finish=blocks?gates[GATES-1].z()+1.65:z+1.15;""",
        ),
        ("static final class World {", "static class World {"),
        (
            "        /** Top-down RGB.",
            """        /** Override only for a separate fixture with solid gate slabs. */
        boolean solid(){return false;}
        int slabs(int c,double near,double eye,double dx,double up,double dz){return c;}

        /** Top-down RGB.""",
        ),
        (
            "            double eye=y+EYES;",
            "            double eye=y+EYES;\n            boolean blocks=solid();",
        ),
        (
            "                    if(dz>.001)for(int j=gate;j<GATES;j++) {",
            """                    if(blocks)c=slabs(c,near,eye,dx,up,dz);
                    else if(dz>.001)for(int j=gate;j<GATES;j++) {""",
        ),
    ]:
        if source.count(old) != 1:
            raise ValueError("Ambiguous renderer change")
        source = source.replace(old, new)
    target = root / SOURCE.name
    with target.open("x", encoding="utf8", newline="\n") as out:
        out.write(source)
    if sha(target) != DERIVED:
        raise ValueError("Unexpected generated renderer")
    return target
