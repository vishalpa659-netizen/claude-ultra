# ======================================================
# gui_server.py  —  AI Signal Engine v6  (FastAPI)
# Serves the trading_gui.html dashboard
#
# Endpoints
# ─────────────────────────────────────────────────────
#  GET  /                      → serve trading_gui.html
#  GET  /api/status            → bot alive + DB ok
#  GET  /api/signals           → last 50 signals from DB
#  GET  /api/scoreboard        → wins/losses/running + per-symbol
#  GET  /api/filters           → current gui_filters.json
#  POST /api/filters           → save gui_filters.json (+ broadcast WS)
#  GET  /api/log               → last 300 log entries (level/time/msg)
#  POST /api/log/clear         → clear in-memory log buffer
#  POST /api/bot/start         → spawn ai_trading_bot_v5.py in subprocess
#  POST /api/bot/stop          → kill bot subprocess
#  POST /api/open_signals/clear→ wipe open_signals.json
#  WS   /ws                    → live push: new_signal, log, bot_status, filters
# ======================================================

import asyncio
import json
import os
import subprocess
import sys
import sqlite3
import threading
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

# ── file paths (same dir as bot) ──────────────────────────────
BASE_DIR          = Path(__file__).parent
DATABASE          = BASE_DIR / "ai_trading.db"
GUI_FILTER_FILE   = BASE_DIR / "gui_filters.json"
OPEN_SIGNALS_FILE = BASE_DIR / "open_signals.json"
SIGNAL_FILE       = BASE_DIR / "signal_history.json"
GUI_HTML          = BASE_DIR / "trading_gui_v2.html"   # updated GUI
BOT_SCRIPT        = BASE_DIR / "ai_trading_bot_v5.py"
LEARNING_FILE     = BASE_DIR / "learning_state.json"
LOG_FILE          = BASE_DIR / "gui_runtime.log"
LOG_MAX_ENTRIES   = 1000

# ── default filters ───────────────────────────────────────────
FILTER_DEFAULTS = {
    "killzone":       False,
    "calendar":       True,
    "spread":         True,
    "volatility":     True,
    "market_quality": True,
    "regime":         True,
    "mtf":            True,
    "telegram":       True,
    "disabled_pairs": [],
}

# ── log buffer (in-memory, 1000 entries) ──────────────────────
_log_buffer: deque = deque(maxlen=LOG_MAX_ENTRIES)
_log_lock = threading.Lock()

# ── bot subprocess handle ─────────────────────────────────────
_bot_proc: Optional[subprocess.Popen] = None
_bot_lock = threading.Lock()

# ── event loop reference (set once server is running) ─────────
_event_loop: Optional[asyncio.AbstractEventLoop] = None

# ── WebSocket connection manager ──────────────────────────────
class ConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, data: dict):
        dead = []
        for ws in self.active:
            try:
                await ws.send_json(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

manager = ConnectionManager()

# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════

def _now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")

def _now_full() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def _db_conn():
    conn = sqlite3.connect(str(DATABASE), timeout=5, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def _read_filters() -> dict:
    try:
        with open(GUI_FILTER_FILE) as f:
            data = json.load(f)
        return {**FILTER_DEFAULTS, **data}
    except Exception:
        return dict(FILTER_DEFAULTS)

def _write_filters(data: dict):
    merged = {**FILTER_DEFAULTS, **data}
    with open(GUI_FILTER_FILE, "w") as f:
        json.dump(merged, f, indent=2)
    return merged

def _read_open_signals() -> list:
    try:
        with open(OPEN_SIGNALS_FILE) as f:
            return json.load(f)
    except Exception:
        return []

def _read_log_file(limit: int = LOG_MAX_ENTRIES) -> list:
    try:
        with open(LOG_FILE, encoding="utf-8") as f:
            lines = deque(f, maxlen=limit)
    except Exception:
        return []

    entries = []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            entries.append(json.loads(raw))
        except Exception:
            entries.append({"level": "t", "date": "", "time": "", "msg": raw})
    return entries

def _bot_running() -> bool:
    global _bot_proc
    with _bot_lock:
        if _bot_proc is None:
            return False
        ret = _bot_proc.poll()
        return ret is None

def _find_running_bot() -> bool:
    """Check if bot script is already running as an OS process (survives server restarts)."""
    try:
        import psutil
        bot_name = BOT_SCRIPT.name  # "ai_trading_bot_v5.py"
        for p in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmd = " ".join(p.info["cmdline"] or [])
                if bot_name in cmd and p.pid != os.getpid():
                    return True
            except Exception:
                continue
    except ImportError:
        pass  # psutil not installed — skip
    return False

def _db_ok() -> bool:
    try:
        conn = _db_conn()
        conn.execute("SELECT 1 FROM signals LIMIT 1")
        conn.close()
        return True
    except Exception:
        return False

# ── log helpers ───────────────────────────────────────────────

def add_log(msg: str, level: str = "t"):
    """Add entry to the log history and broadcast to WS clients."""
    now = datetime.now()
    entry = {
        "level": level,
        "date":  now.strftime("%Y-%m-%d"),
        "time":  now.strftime("%H:%M:%S"),
        "msg":   str(msg),
    }
    with _log_lock:
        _log_buffer.append(entry)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass
    # only broadcast if event loop is ready
    if _event_loop is not None:
        try:
            asyncio.run_coroutine_threadsafe(
                manager.broadcast({"type": "log", "data": entry}),
                _event_loop
            )
        except Exception:
            pass

def _print_and_log(msg: str, level: str = "t"):
    print(f"[gui_server] {msg}")
    add_log(msg, level)

# ── bot stdout reader thread ──────────────────────────────────

def _bot_reader_thread(proc: subprocess.Popen):
    """Read bot stdout line-by-line and forward to log buffer + WS."""
    for raw in proc.stdout:
        line = raw.rstrip()
        if not line:
            continue
        ll = line.lower()
        if any(x in ll for x in ["[error]", "error:", "traceback", "exception", "symbol error", "main loop error"]):
            level = "err"
        elif any(x in ll for x in ["warn", "skipping", "blocked", "outside killzone", "calendar block", "high spread", "low volatility", "weak market"]):
            level = "warn"
        elif any(x in ll for x in ["buy", "sell", "signal", "win", "loss", "tp ✓", "sl ✗", "closed", "opened", "alert", "regime"]):
            level = "acc"
        elif any(x in ll for x in ["[guard]", "[pairgate]", "[qualitygate]", "[autolearn]", "[twelvedata]", "[session]"]):
            level = "info"
        else:
            level = "t"
        add_log(line, level)

    # process ended
    if _event_loop is not None:
        try:
            asyncio.run_coroutine_threadsafe(
                manager.broadcast({"type": "bot_status", "running": False}),
                _event_loop
            )
        except Exception:
            pass
    add_log("Bot process exited.", "warn")

# ══════════════════════════════════════════════════════════════
# LIFESPAN (replaces deprecated on_event)
# ══════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _event_loop
    _event_loop = asyncio.get_event_loop()
    add_log("AI Signal Engine GUI Server v6 started.", "acc")
    add_log("Dashboard → http://localhost:8000", "info")
    add_log(f"Database  → {DATABASE}", "info")
    if not DATABASE.exists():
        add_log("WARNING: ai_trading.db not found — start the bot first.", "warn")
    yield
    # shutdown
    global _bot_proc
    with _bot_lock:
        if _bot_proc and _bot_proc.poll() is None:
            _bot_proc.terminate()
    add_log("Server shutting down.", "warn")

# ══════════════════════════════════════════════════════════════
# FASTAPI APP
# ══════════════════════════════════════════════════════════════

app = FastAPI(title="AI Signal Engine v6", lifespan=lifespan)

# Allow browser requests from any origin (needed when opening HTML directly)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── serve dashboard HTML ──────────────────────────────────────
@app.get("/")
async def serve_gui():
    if GUI_HTML.exists():
        return FileResponse(str(GUI_HTML), media_type="text/html")
    return JSONResponse({"error": "GUI file not found"}, status_code=404)

# ── status ────────────────────────────────────────────────────
@app.get("/api/status")
async def api_status():
    running = _bot_running() or _find_running_bot()
    return {
        "mt5_ok":      _db_ok(),
        "bot_running": running,
        "time":        _now_full(),
    }

# ── signals ───────────────────────────────────────────────────
@app.get("/api/signals")
async def api_signals():
    try:
        conn = _db_conn()
        rows = conn.execute("""
            SELECT symbol, signal, probability, trend, regime, killzone,
                   entry, sl, tp, status, result, minutes_taken, time, closed_time
            FROM   signals
            ORDER  BY rowid DESC
            LIMIT  50
        """).fetchall()
        conn.close()

        open_sigs = _read_open_signals()
        open_map  = {s["symbol"]: s for s in open_sigs if s.get("signal") in ("BUY","SELL")}

        out = []
        for r in rows:
            d = dict(r)
            live = open_map.get(d["symbol"])
            if live and d["result"] == "RUNNING":
                d["result"] = "RUNNING"
                d["status"] = "RUNNING"
                for k in ("mtf_confirmation","structure","order_block","fvg",
                          "quality_score","entry_type","entry_reason","bytez_reason"):
                    if k in live:
                        d[k] = live[k]
            out.append(d)
        return out
    except Exception as e:
        add_log(f"api_signals error: {e}", "err")
        return []

# ── scoreboard ────────────────────────────────────────────────
@app.get("/api/scoreboard")
async def api_scoreboard():
    try:
        conn = _db_conn()

        counts = {row[0]: row[1] for row in conn.execute(
            "SELECT result, COUNT(*) FROM signals WHERE signal != 'HOLD' GROUP BY result"
        ).fetchall()}
        wins    = counts.get("WIN",     0)
        losses  = counts.get("LOSS",    0)
        running = counts.get("RUNNING", 0)
        expired = counts.get("EXPIRED", 0)
        total_c = wins + losses
        win_rate = round(wins / total_c * 100, 1) if total_c else 0

        sym_rows = conn.execute("""
            SELECT symbol,
                   SUM(CASE WHEN result='WIN'  THEN 1 ELSE 0 END) wins,
                   SUM(CASE WHEN result='LOSS' THEN 1 ELSE 0 END) losses,
                   COUNT(*) total
            FROM   signals
            WHERE  signal != 'HOLD'
            GROUP  BY symbol
            ORDER  BY total DESC
        """).fetchall()
        conn.close()

        try:
            with open(LEARNING_FILE) as f:
                learn = json.load(f)
        except Exception:
            learn = {}

        symbols = []
        for r in sym_rows:
            ls = learn.get(r["symbol"], {})
            symbols.append({
                "symbol":   r["symbol"],
                "wins":     r["wins"],
                "losses":   r["losses"],
                "total":    r["total"],
                "min_prob": ls.get("min_prob", 60),
                "streak":   ls.get("streak",   0),
            })

        return {
            "wins":     wins,
            "losses":   losses,
            "running":  running,
            "expired":  expired,
            "win_rate": win_rate,
            "symbols":  symbols,
        }
    except Exception as e:
        add_log(f"api_scoreboard error: {e}", "err")
        return {"wins":0,"losses":0,"running":0,"expired":0,"win_rate":0,"symbols":[]}

# ── filters ───────────────────────────────────────────────────
@app.get("/api/filters")
async def api_get_filters():
    return _read_filters()

@app.post("/api/filters")
async def api_post_filters(payload: dict):
    try:
        merged = _write_filters(payload)
        await manager.broadcast({"type": "filters", "data": merged})
        disabled = merged.get("disabled_pairs", [])
        disabled_text = ", ".join(disabled) if disabled else "None"
        add_log(f"[PairGate] Disabled pairs updated ({len(disabled)}): {disabled_text}", "info")
        return {"ok": True}
    except Exception as e:
        add_log(f"api_post_filters error: {e}", "err")
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=500)

# ── log ───────────────────────────────────────────────────────
@app.get("/api/log")
async def api_get_log():
    # prefer disk log (survives restarts); fall back to in-memory
    disk_log = _read_log_file(LOG_MAX_ENTRIES)
    if disk_log:
        return disk_log
    with _log_lock:
        return list(_log_buffer)

@app.post("/api/log/clear")
async def api_clear_log():
    with _log_lock:
        _log_buffer.clear()
    try:
        open(LOG_FILE, "w", encoding="utf-8").close()
    except Exception:
        pass
    add_log("Log cleared by user.", "info")
    return {"ok": True}

# ── bot control ───────────────────────────────────────────────
@app.post("/api/bot/start")
async def api_bot_start():
    global _bot_proc
    with _bot_lock:
        if _bot_proc and _bot_proc.poll() is None:
            return {"ok": False, "msg": "Bot already running", "pid": _bot_proc.pid}
        try:
            _bot_proc = subprocess.Popen(
                [sys.executable, "-u", str(BOT_SCRIPT)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(BASE_DIR),
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            t = threading.Thread(target=_bot_reader_thread, args=(_bot_proc,), daemon=True)
            t.start()
            pid = _bot_proc.pid
        except Exception as e:
            add_log(f"Failed to start bot: {e}", "err")
            return JSONResponse({"ok": False, "msg": str(e)}, status_code=500)

    add_log(f"Bot started (PID {pid})", "acc")
    await manager.broadcast({"type": "bot_status", "running": True})
    return {"ok": True, "pid": pid}

@app.post("/api/bot/stop")
async def api_bot_stop():
    global _bot_proc
    with _bot_lock:
        if _bot_proc is None or _bot_proc.poll() is not None:
            return {"ok": False, "msg": "Bot not running"}
        _bot_proc.terminate()
        try:
            _bot_proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            _bot_proc.kill()
        _bot_proc = None

    add_log("Bot stopped by user.", "warn")
    await manager.broadcast({"type": "bot_status", "running": False})
    return {"ok": True}

# ── open signals clear ────────────────────────────────────────
@app.post("/api/open_signals/clear")
async def api_clear_open():
    try:
        with open(OPEN_SIGNALS_FILE, "w") as f:
            json.dump([], f)
        add_log("Open signals cleared by user.", "warn")
        return {"ok": True}
    except Exception as e:
        add_log(f"clear_open_signals error: {e}", "err")
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=500)

# ══════════════════════════════════════════════════════════════
# WEBSOCKET
# ══════════════════════════════════════════════════════════════

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await manager.connect(ws)
    add_log("GUI client connected via WebSocket.", "info")
    try:
        await ws.send_json({"type": "bot_status", "running": _bot_running() or _find_running_bot()})
        await ws.send_json({"type": "filters",    "data":    _read_filters()})
    except Exception:
        pass

    try:
        while True:
            data = await ws.receive_json()
            if data.get("type") == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        manager.disconnect(ws)
        add_log("GUI client disconnected.", "t")
    except Exception:
        manager.disconnect(ws)

# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("  AI Signal Engine  —  GUI Server v6")
    print("  http://localhost:8000")
    print("=" * 55)
    uvicorn.run(
        "gui_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="warning",
    )
