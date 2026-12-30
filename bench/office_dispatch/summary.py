"""Все попытки входят в сводку, включая неудачи и частичные трассы."""

from __future__ import annotations

import statistics


def median(records, field):
    values = [r[field] for r in records if field in r]
    return round(statistics.median(values), 3) if values else None


def metrics(rows):
    web = [r for t in rows for r in t.get("web", ())]
    win = [r for t in rows for r in t.get("native", ())]
    terminal = [t for t in rows if t.get("end") == "ok" and t["ok"]]
    valid = [t for t in rows if t["ok"]]
    spoken = [t for t in rows if "voice" in t]
    return {
        "sessions": len(rows),
        "passed": len(valid),
        "documents": len(terminal),
        "drafts": sum(t["goal"]["mail"] for t in terminal),
        "expected_stops": len(valid) - len(terminal),
        "source_preserved": sum("input" in t for t in valid),
        "voice_passed": sum(t["ok"] for t in spoken),
        "voice_count": len(spoken),
        "browser_frames": len(web),
        "browser_clicks": sum(
            len(t.get("web_log", {}).get("actions", [])) for t in rows
        ),
        "bad_browser_clicks": sum(t.get("web_log", {}).get("bad", 0) for t in rows),
        "wheels": sum(r.get("action") in ("scan", "up") for r in web),
        "native_frames": len(win),
        "native_clicks": sum(r.get("action") == "next" for r in win),
        "native_drags": sum(r.get("role") == "drag" for r in win),
        "observed_lost": sum(r.get("correction") == "lost" for r in win),
        "observed_slip": sum(r.get("correction") == "repair" for r in win),
        "audited_rows": sum(len(t["receipt"]) for t in terminal),
        "audited_median_ms": median(terminal, "elapsed_ms"),
        "web_vision_median_ms": median(web, "vision_ms"),
        "win_vision_median_ms": median(win, "vision_ms"),
        "policy_median_us": median(web + win, "policy_us"),
    }
