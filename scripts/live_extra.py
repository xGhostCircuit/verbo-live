"""More live-service monitors (2026-12-20). READ-ONLY towards the app. Usage: live_extra.py OUT MODE
sound_loss  - sound the app received vs wall clock (USB drop-outs = speech never heard) -> sound_loss.csv
raw_audio   - the mixer exactly as it arrives (48 kHz, both channels, NO boost) -> raw_NNN.flac, to tune the boost later
app_log     - copies the app's log and reports new warnings/errors -> app_log_live.log
network     - every 10 s: time to OpenAI, Claude, Cloudflare phone page, router -> network.csv (no keys are sent)
phone_tap   - every event a phone on the church Wi-Fi gets, with arrival times -> phone_events.jsonl
phone_sound - the continuous sound a locked phone plays, saved as it arrives -> phone_stream.mp3
sentences   - first seen / changed / spoken time of every sentence -> sentences.jsonl"""
import asyncio, json, os, re, socket, subprocess, sys, time, urllib.request
from datetime import datetime
from pathlib import Path
OUT, MODE = Path(sys.argv[1]), sys.argv[2]
APP = Path.home() / "Library/Application Support/ChurchTranslate Pro"; PHONE = "127.0.0.1:8780"
def public_url():
    """This church's own internet address, from the running app."""
    r = urllib.request.Request("http://127.0.0.1:8765/api/listener/status", headers={"x-operator-token": (Path.home() / "Library/Application Support/ChurchTranslate Pro/operator.token").read_text().strip()})
    return json.load(urllib.request.urlopen(r, timeout=5))["remote"]["url"]

def say(m): print(f"{datetime.now():%H:%M:%S} {m}", flush=True)
def get(p):
    r = urllib.request.Request(f"http://127.0.0.1:8765/api/{p}", headers={"x-operator-token": (APP / "operator.token").read_text().strip()})
    return json.load(urllib.request.urlopen(r, timeout=8))

def sound_loss():
    f = open(OUT / "sound_loss.csv", "a", buffering=1); sid = None; base = None; worst = 0.0
    while True:
        try:
            st = get("session"); s = st.get("session"); cur = s and s["session_id"]; a = get("audio/status")
            rec = (st.get("asr") or {}).get("received_s") or 0; now = time.time()
            if cur != sid: sid, base, worst = cur, None, 0.0; say(f"sound-loss watch: session {sid}")
            if sid and rec > 5:
                base = (now - rec) if base is None else min(base, now - rec)
                lost = now - rec - base; f.write(f"{now:.1f},{rec:.2f},{lost:.2f},{a['dropped_blocks']},{a['reconnects']},{a['state']}\n")
                if lost > worst + 1.5: worst = lost; say(f"SOUND LOST: {lost:.1f} s of the room never reached the translator (dropped {a['dropped_blocks']}, reconnects {a['reconnects']})")
            dev = (a.get("device") or {}).get("name")
            if dev != getattr(sound_loss, "dev", dev): say(f"INPUT CHANGED: {sound_loss.dev} -> {dev}")
            sound_loss.dev = dev
        except Exception as e: say(f"sound-loss watch: {e!r}")  # noqa: BLE001
        time.sleep(2)

def raw_audio():
    import sounddevice as sd, soundfile as sf
    name = os.environ.get("WATCH_DEVICE", "USB Audio CODEC"); n = 0
    i = next(i for i, d in enumerate(sd.query_devices()) if name in d["name"] and d["max_input_channels"] > 0)
    with sd.InputStream(device=i, channels=2, samplerate=48000, dtype="float32", blocksize=4800) as s:
        say("raw recorder started")
        while True:
            while (OUT / f"raw_{n:03d}.flac").exists(): n += 1
            with sf.SoundFile(OUT / f"raw_{n:03d}.flac", "w", 48000, 2, format="FLAC", subtype="PCM_24") as f:
                for _ in range(6000):
                    x, over = s.read(4800); f.write(x)
                    if over: say("raw recorder: overflow (sound lost in the recorder)")

def app_log():
    out = open(OUT / "app_log_live.log", "a", buffering=1)
    p = subprocess.Popen(["tail", "-n", "0", "-F", str(APP / "logs/churchtranslate.log")], stdout=subprocess.PIPE, text=True, errors="replace")
    say("app log watch started")
    for l in p.stdout:
        out.write(l)
        if re.search(r" (WARNING|ERROR|CRITICAL) |Traceback|auto input", l): say("APP LOG: " + l.strip()[:220])

def network():
    f = open(OUT / "network.csv", "a", buffering=1); bad = {}
    gw = re.search(r"gateway: (\S+)", subprocess.run(["route", "-n", "get", "default"], capture_output=True, text=True).stdout)
    def tcp(h):
        t = time.time()
        try: socket.create_connection((h, 443), timeout=5).close(); return round((time.time() - t) * 1000)
        except OSError: return None
    def page():
        t = time.time()
        try: urllib.request.urlopen(urllib.request.Request(public_url() + "healthz", headers={"User-Agent": "Mozilla/5.0"}), timeout=8).read(); return round((time.time() - t) * 1000)
        except Exception: return None  # noqa: BLE001
    def router():
        r = subprocess.run(["ping", "-c", "1", "-t", "2", gw.group(1)], capture_output=True, text=True).stdout if gw else ""
        m = re.search(r"time=([\d.]+)", r); return float(m.group(1)) if m else None
    say("network watch started")
    while True:
        v = {"openai": tcp("api.openai.com"), "claude": tcp("api.anthropic.com"), "phone page": page(), "router": router()}
        f.write(f"{time.time():.0f}," + ",".join("" if x is None else str(x) for x in v.values()) + "\n")
        for k, x in v.items():
            slow = x is None or x > 1500; bad[k] = bad.get(k, 0) + 1 if slow else 0
            if bad[k] == 2 and k != "router": say(f"INTERNET: {k} {'not answering' if x is None else f'slow ({x} ms)'}")
        time.sleep(10)

async def phone_tap():
    import websockets
    f = open(OUT / "phone_events.jsonl", "a", buffering=1)
    while True:
        try:
            async with websockets.connect(f"ws://{PHONE}/ws", open_timeout=10) as ws:
                say("phone tap connected")
                async for m in ws:
                    try: e = json.loads(m)
                    except ValueError: continue
                    f.write(json.dumps({"_t": round(time.time(), 3), **e}, ensure_ascii=False) + "\n")
        except Exception as e: say(f"phone tap disconnected: {e!r}"); await asyncio.sleep(5)  # noqa: BLE001

def phone_sound():
    f = open(OUT / "phone_stream.mp3", "ab", buffering=0); m = open(OUT / "phone_stream_times.csv", "a", buffering=1); last = 0.0
    while True:
        try:
            r = urllib.request.urlopen(f"http://{PHONE}/stream.mp3", timeout=30); say("phone sound connected")
            while b := r.read1(4096):
                t = time.time()
                if last and t - last > 4: say(f"PHONE SOUND GAP: {t - last:.1f} s with no data")
                f.write(b); m.write(f"{t:.2f},{f.tell()}\n"); last = t
            say("phone sound ended")
        except Exception as e: say(f"phone sound: {e!r}")  # noqa: BLE001
        last = 0.0; time.sleep(5)

def sentences():
    f = open(OUT / "sentences.jsonl", "a", buffering=1); seen = {}; sid = None; say("sentence watch started")
    while True:
        try:
            s = get("session").get("session"); cur = s and s["session_id"]
            if cur != sid: sid, seen = cur, {}
            if sid:
                for kind, key in (("translations", "translations"), ("speech", "speech"), ("segments", "segments")):
                    d = get(f"sessions/{sid}/{kind}"); rows = d if isinstance(d, list) else next((v for v in d.values() if isinstance(v, list)), [])
                    for r in rows:
                        i = (kind, r.get("thought_id") or r.get("segment_id") or r.get("id")); h = json.dumps(r, sort_keys=True, ensure_ascii=False)
                        if seen.get(i) != h: seen[i] = h; f.write(json.dumps({"_t": round(time.time(), 2), "_kind": kind, **r}, ensure_ascii=False) + "\n")
        except Exception as e: say(f"sentence watch: {e!r}"); time.sleep(5)  # noqa: BLE001
        time.sleep(3)

fn = {k: globals()[k] for k in ("sound_loss", "raw_audio", "app_log", "network", "phone_tap", "phone_sound", "sentences")}[MODE]
asyncio.run(fn()) if asyncio.iscoroutinefunction(fn) else fn()
