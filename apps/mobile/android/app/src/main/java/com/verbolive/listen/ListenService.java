package com.verbolive.listen;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.net.Uri;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.core.app.NotificationCompat;
import androidx.core.app.ServiceCompat;
import androidx.media3.common.AudioAttributes;
import androidx.media3.common.C;
import androidx.media3.common.MediaItem;
import androidx.media3.common.PlaybackException;
import androidx.media3.common.PlaybackParameters;
import androidx.media3.common.Player;
import androidx.media3.exoplayer.ExoPlayer;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.Iterator;
import java.util.LinkedHashSet;
import java.util.concurrent.TimeUnit;

import okhttp3.Call;
import okhttp3.Callback;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.Response;
import okhttp3.WebSocket;
import okhttp3.WebSocketListener;

/**
 * Keeps the connection to the church computer and plays the interpretation, also with the screen locked.
 * The audio rules are the phone page's (listen.js onSpeak/playNext), so the app sounds the same as the browser:
 * each sentence once, in order, never overlapping, PLAY_DELAY_MS after the church voice began it, a little faster
 * only when really behind. All state lives on the main thread; network callbacks post back to it.
 */
public class ListenService extends Service {
    /** Where events for the page go (MainActivity's WebView); null when no screen is open. */
    public interface Sink { void send(String json); }

    static final String ACTION_STOP = "com.verbolive.listen.STOP";
    static final String ACTION_PAUSE = "com.verbolive.listen.PAUSE";
    static final String CHANNEL = "listening";
    static final int NOTE_ID = 1;

    // same numbers as listen.js
    static final long PLAY_DELAY_MS = 4000;
    static final long READY_WAIT_MS = 4000;
    static final float CATCH_UP_RATE = 1.15f;
    static final long WATCHDOG_MS = 25000;  // the server pings every 10 s

    @Nullable static ListenService instance;
    @Nullable static Sink sink;

    final Handler main = new Handler(Looper.getMainLooper());
    OkHttpClient http;
    ExoPlayer player;
    @Nullable WebSocket ws;
    int generation = 0;  // ignore callbacks from an old connection
    @Nullable String base;  // e.g. https://church.example.com  (no trailing slash)

    // listening
    boolean started = false, foreground = false, paused = false, muted = false;
    String mode = "both";
    float volume = 1f;
    int seq = -1, retry = 0;
    @Nullable String sessionId;
    long lastMessage = 0;
    @Nullable String hello;  // last "hello" event, replayed when the page (re)attaches
    String connKind = "wait", connKey = "connecting";

    static final class Clip {
        String key, id, url;
        long due;
        @Nullable File file;
        boolean readyDone, readyWait, done;
    }
    final ArrayDeque<Clip> queue = new ArrayDeque<>();
    @Nullable Clip current;
    final LinkedHashSet<String> played = new LinkedHashSet<>();
    boolean dueScheduled = false;

    @Nullable PowerManager.WakeLock wake;
    @Nullable WifiManager.WifiLock wifi;

    // ------------------------------------------------------------------ lifecycle
    @Override public void onCreate() {
        super.onCreate();
        instance = this;
        http = new OkHttpClient.Builder()
                .connectTimeout(10, TimeUnit.SECONDS)
                .readTimeout(0, TimeUnit.SECONDS)
                .build();
        player = new ExoPlayer.Builder(this).build();
        player.setAudioAttributes(new AudioAttributes.Builder()
                .setUsage(C.USAGE_MEDIA).setContentType(C.AUDIO_CONTENT_TYPE_SPEECH).build(), true);
        player.setHandleAudioBecomingNoisy(true);  // headphones unplugged: pause instead of the loudspeaker
        player.addListener(new Player.Listener() {
            @Override public void onPlaybackStateChanged(int state) {
                if (state == Player.STATE_ENDED) finishCurrent();
            }
            @Override public void onPlayerError(@NonNull PlaybackException error) { finishCurrent(); }
            @Override public void onPlayWhenReadyChanged(boolean playWhenReady, int reason) {
                // a phone call ended (transient loss) resumes by itself; another app or unplugged headphones = pause
                if (!playWhenReady && (reason == Player.PLAY_WHEN_READY_CHANGE_REASON_AUDIO_FOCUS_LOSS
                        || reason == Player.PLAY_WHEN_READY_CHANGE_REASON_AUDIO_BECOMING_NOISY)) setPaused(true);
            }
        });
        File dir = clipDir();
        File[] old = dir.listFiles();
        if (old != null) for (File f : old) //noinspection ResultOfMethodCallIgnored
            f.delete();
    }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent != null ? intent.getAction() : null;
        if (ACTION_STOP.equals(action)) stopListening();
        else if (ACTION_PAUSE.equals(action)) setPaused(!paused);
        return START_NOT_STICKY;
    }

    @Override public void onDestroy() {
        disconnect();
        releaseLocks();
        player.release();
        instance = null;
        super.onDestroy();
    }

    @Nullable @Override public IBinder onBind(Intent intent) { return null; }

    static ListenService get(Context ctx) {
        if (instance == null) ctx.startService(new Intent(ctx, ListenService.class));
        return instance;
    }

    // ------------------------------------------------------------------ from the page (main thread)
    /** The church page opened (or reloaded): connect if needed and tell it where things are. */
    void attach(String churchBase) {
        if (!churchBase.equals(base)) {
            clearQueue();
            stopCurrent();
            base = churchBase;
            sessionId = null;
            seq = -1;
            hello = null;
            reconnect(0);
        }
        emit("_conn", obj("kind", connKind, "key", connKey));
        if (hello != null && sink != null) sink.send(hello);
        if (ws != null && sessionId != null) resync();  // the page lost its text when it reloaded: send a fresh copy
        emit("_started", obj("started", started, "mode", mode));
        emitAudio(true);
        emit("_paused", obj("paused", paused));
    }

    void start(String newMode, float vol, boolean mute) {
        mode = newMode;
        volume = vol;
        muted = mute;
        started = true;
        paused = false;
        applyVolume();
        if (!"text".equals(mode)) goForeground();
        emit("_started", obj("started", true, "mode", mode));
    }

    void setVolume(float vol, boolean mute) { volume = vol; muted = mute; applyVolume(); }

    /** "Back to live": keep only the newest waiting sentence (the text of skipped ones stays on screen). */
    void skip() {
        Clip last = queue.pollLast();
        clearQueue();
        if (last != null) queue.add(last);
        stopCurrent();
        playNext();
    }

    void setPaused(boolean p) {
        paused = p;
        if (p) { clearQueue(); stopCurrent(); }
        emit("_paused", obj("paused", p));
        emitAudio(false);
        if (foreground) notifyNow();
    }

    void stopListening() {
        started = false;
        paused = false;
        clearQueue();
        stopCurrent();
        releaseLocks();
        if (foreground) {
            ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE);
            foreground = false;
        }
        emit("_started", obj("started", false, "mode", mode));
        emitAudio(true);
        if (sink == null) stopSelf();
    }

    /** The screen closed for good: nothing to keep running unless sound is on. */
    void screenGone() { if (!started) stopSelf(); }

    // ------------------------------------------------------------------ connection
    void reconnect(long delay) {
        disconnect();
        final int gen = generation;
        main.postDelayed(() -> { if (gen == generation) connect(); }, delay);
    }

    void disconnect() {
        generation++;
        if (ws != null) ws.cancel();
        ws = null;
    }

    void connect() {
        if (base == null) return;
        final int gen = ++generation;
        String q = "";
        if (sessionId != null) {
            q = "?after=" + seq + "&session=" + URLEncoder.encode(sessionId, StandardCharsets.UTF_8);
        }
        String url = base.replaceFirst("^http", "ws") + "/ws" + q;
        setConn("wait", retry > 0 ? "reconnecting" : "connecting");
        lastMessage = SystemClock.elapsedRealtime();
        ws = http.newWebSocket(new Request.Builder().url(url).build(), new WebSocketListener() {
            @Override public void onOpen(@NonNull WebSocket s, @NonNull Response r) {
                main.post(() -> { if (gen == generation) { retry = 0; setConn("ok", "online"); } });
            }
            @Override public void onMessage(@NonNull WebSocket s, @NonNull String text) {
                main.post(() -> { if (gen == generation) handle(text); });
            }
            @Override public void onClosed(@NonNull WebSocket s, int code, @NonNull String reason) {
                main.post(() -> { if (gen == generation) lost(); });
            }
            @Override public void onFailure(@NonNull WebSocket s, @NonNull Throwable t, @Nullable Response r) {
                main.post(() -> { if (gen == generation) lost(); });
            }
        });
        main.postDelayed(new Runnable() {
            @Override public void run() {
                if (gen != generation) return;
                if (SystemClock.elapsedRealtime() - lastMessage > WATCHDOG_MS) { lost(); return; }
                main.postDelayed(this, 5000);
            }
        }, 5000);
    }

    void lost() {
        setConn("bad", "offline");
        long wait = Math.min(10000, 1000L << Math.min(retry++, 4));
        reconnect(wait);
    }

    void handle(String text) {
        lastMessage = SystemClock.elapsedRealtime();
        JSONObject ev;
        try { ev = new JSONObject(text); } catch (JSONException e) { return; }
        if (ev.has("seq")) seq = Math.max(seq, ev.optInt("seq", seq));
        String type = ev.optString("type");
        JSONObject d = ev.optJSONObject("data");
        switch (type) {
            case "ping":
                if (ws != null && ev.has("t")) ws.send("{\"type\":\"pong\",\"t\":" + ev.optDouble("t") + "}");
                return;  // the page doesn't need it
            case "hello":
                hello = text;
                break;
            case "snapshot":
                if (d != null) {
                    JSONObject s = d.optJSONObject("session");
                    sessionId = s != null ? s.optString("id", null) : null;
                    if (d.has("seq")) seq = d.optInt("seq", seq);
                }
                break;
            case "session":
                if (d != null) {
                    String id = d.optString("id", null);
                    if (id != null && !id.equals(sessionId)) clearQueue();
                    sessionId = id;
                }
                break;
            case "speak":
                if (d != null) onSpeak(ev.optInt("seq", -1), d);
                return;  // the app plays it; the page only hears what is playing (_audio)
            case "stop":
                if (d != null && current != null && d.optString("id").equals(current.id)) {
                    stopCurrent();
                    playNext();
                }
                return;
            default:
                break;
        }
        if (sink != null) sink.send(text);
    }

    /** A reloaded page gets a fresh copy of the text (same data as the server's own "snapshot"). */
    void resync() {
        final int gen = generation;
        http.newCall(new Request.Builder().url(base + "/api/state").build()).enqueue(new Callback() {
            @Override public void onFailure(@NonNull Call call, @NonNull IOException e) { }
            @Override public void onResponse(@NonNull Call call, @NonNull Response r) throws IOException {
                String body = r.isSuccessful() && r.body() != null ? r.body().string() : null;
                r.close();
                if (body == null) return;
                main.post(() -> {
                    if (gen != generation || sink == null) return;
                    sink.send("{\"type\":\"snapshot\",\"seq\":" + seq + ",\"data\":" + body + "}");
                });
            }
        });
    }

    void setConn(String kind, String key) {
        connKind = kind;
        connKey = key;
        emit("_conn", obj("kind", kind, "key", key));
    }

    // ------------------------------------------------------------------ audio (listen.js onSpeak / playNext)
    void onSpeak(int evSeq, JSONObject d) {
        String audio = d.optString("audio", "");
        String key = audio.isEmpty() ? String.valueOf(evSeq) : audio;
        if (!started || paused || "text".equals(mode) || audio.isEmpty() || played.contains(key)) return;
        played.add(key);
        if (played.size() > 3000) { Iterator<String> it = played.iterator(); it.next(); it.remove(); }
        Clip c = new Clip();
        c.key = key;
        c.id = d.optString("id");
        c.url = Uri.parse(base).buildUpon().encodedPath(Uri.parse(audio).getEncodedPath()).build().toString();
        double age = d.optDouble("age_ms", Double.NaN);
        long now = SystemClock.elapsedRealtime();
        c.due = !Double.isNaN(age) && age > 1000 ? now - (long) age + PLAY_DELAY_MS : now;
        queue.add(c);
        download(c);
        playNext();
    }

    /** Download while the previous sentence plays, so the next one starts at once (live 2026-11-18). */
    void download(Clip c) {
        http.newCall(new Request.Builder().url(c.url).build()).enqueue(new Callback() {
            @Override public void onFailure(@NonNull Call call, @NonNull IOException e) { main.post(() -> ready(c, null)); }
            @Override public void onResponse(@NonNull Call call, @NonNull Response r) {
                File f = null;
                if (r.isSuccessful() && r.body() != null) {
                    File out = new File(clipDir(), Integer.toHexString(c.key.hashCode()) + "-" + SystemClock.elapsedRealtimeNanos() + ".mp3");
                    try (InputStream in = r.body().byteStream(); FileOutputStream o = new FileOutputStream(out)) {
                        byte[] buf = new byte[16384];
                        int n;
                        while ((n = in.read(buf)) > 0) o.write(buf, 0, n);
                        f = out;
                    } catch (IOException e) {
                        //noinspection ResultOfMethodCallIgnored
                        out.delete();
                    }
                }
                r.close();
                final File done = f;
                main.post(() -> ready(c, done));
            }
        });
    }

    void ready(Clip c, @Nullable File f) {
        if (c.done) { if (f != null) //noinspection ResultOfMethodCallIgnored
            f.delete(); return; }
        c.file = f;
        c.readyDone = true;
        if (queue.peekFirst() == c) playNext();
    }

    void playNext() {
        emitAudio(false);
        if (current != null || queue.isEmpty() || paused) return;
        Clip head = queue.peekFirst();
        long now = SystemClock.elapsedRealtime();
        long wait = head.due - now;
        if (wait > 30) {
            if (!dueScheduled) {
                dueScheduled = true;
                main.postDelayed(() -> { dueScheduled = false; playNext(); }, wait);
            }
            return;
        }
        if (head.file == null && !head.readyDone) {
            if (!head.readyWait) {
                head.readyWait = true;
                main.postDelayed(() -> { if (!head.readyDone) { head.readyDone = true; playNext(); } }, READY_WAIT_MS);
            }
            return;
        }
        queue.pollFirst();
        current = head;
        Clip next = queue.peekFirst();
        float rate = next != null && now > next.due + 2000 ? CATCH_UP_RATE : 1f;  // only when really behind
        player.setPlaybackParameters(new PlaybackParameters(rate));
        applyVolume();
        player.setMediaItem(MediaItem.fromUri(head.file != null ? Uri.fromFile(head.file) : Uri.parse(head.url)));
        player.prepare();
        player.play();
        emitAudio(true);
    }

    void finishCurrent() {
        if (current == null) return;
        release(current);
        current = null;
        playNext();
        emitAudio(true);
    }

    void stopCurrent() {
        if (current != null) { release(current); current = null; }
        player.stop();
        player.clearMediaItems();
        if (paused) player.setPlayWhenReady(false);
    }

    void clearQueue() {
        for (Clip c : queue) release(c);
        queue.clear();
    }

    void release(Clip c) {
        c.done = true;
        if (c.file != null) { //noinspection ResultOfMethodCallIgnored
            c.file.delete(); c.file = null; }
    }

    void applyVolume() { player.setVolume(muted ? 0f : volume); }

    File clipDir() {
        File d = new File(getCacheDir(), "clips");
        //noinspection ResultOfMethodCallIgnored
        d.mkdirs();
        return d;
    }

    // ------------------------------------------------------------------ to the page
    void emitAudio(boolean withNow) {
        JSONObject o = obj("busy", current != null || !queue.isEmpty(), "queue", queue.size());
        if (withNow) put(o, "now", current != null ? current.id : JSONObject.NULL);
        emit("_audio", o);
    }

    void emit(String type, JSONObject data) {
        if (sink == null) return;
        JSONObject ev = new JSONObject();
        put(ev, "type", type);
        put(ev, "data", data);
        sink.send(ev.toString());
    }

    static JSONObject obj(Object... kv) {
        JSONObject o = new JSONObject();
        for (int i = 0; i + 1 < kv.length; i += 2) put(o, (String) kv[i], kv[i + 1]);
        return o;
    }

    static void put(JSONObject o, String k, Object v) {
        try { o.put(k, v); } catch (JSONException ignored) { }
    }

    // ------------------------------------------------------------------ keep running with the screen locked
    void goForeground() {
        if (!foreground) {
            NotificationManager nm = getSystemService(NotificationManager.class);
            nm.createNotificationChannel(new NotificationChannel(CHANNEL, getString(R.string.channel),
                    NotificationManager.IMPORTANCE_LOW));
            int type = Build.VERSION.SDK_INT >= 29 ? ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK : 0;
            ServiceCompat.startForeground(this, NOTE_ID, note(), type);
            foreground = true;
        }
        if (wake == null) {
            wake = getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "verbolive:listen");
            wake.setReferenceCounted(false);
            wake.acquire(6 * 60 * 60 * 1000L);  // a service is never this long; the lock goes with Stop
        }
        if (wifi == null) {
            WifiManager wm = (WifiManager) getApplicationContext().getSystemService(Context.WIFI_SERVICE);
            int lockMode = Build.VERSION.SDK_INT >= 29 ? WifiManager.WIFI_MODE_FULL_LOW_LATENCY
                    : WifiManager.WIFI_MODE_FULL_HIGH_PERF;
            wifi = wm.createWifiLock(lockMode, "verbolive:listen");
            wifi.setReferenceCounted(false);
            wifi.acquire();
        }
    }

    void releaseLocks() {
        if (wake != null && wake.isHeld()) wake.release();
        wake = null;
        if (wifi != null && wifi.isHeld()) wifi.release();
        wifi = null;
    }

    void notifyNow() { getSystemService(NotificationManager.class).notify(NOTE_ID, note()); }

    Notification note() {
        int flags = PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT;
        PendingIntent open = PendingIntent.getActivity(this, 0,
                new Intent(this, MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), flags);
        PendingIntent pause = PendingIntent.getService(this, 1,
                new Intent(this, ListenService.class).setAction(ACTION_PAUSE), flags);
        PendingIntent stop = PendingIntent.getService(this, 2,
                new Intent(this, ListenService.class).setAction(ACTION_STOP), flags);
        return new NotificationCompat.Builder(this, CHANNEL)
                .setSmallIcon(R.drawable.ic_notify)
                .setContentTitle(getString(paused ? R.string.paused : R.string.listening))
                .setContentText(getString(R.string.listening_text))
                .setContentIntent(open)
                .setOngoing(true)
                .setSilent(true)
                .setCategory(NotificationCompat.CATEGORY_TRANSPORT)
                .setVisibility(NotificationCompat.VISIBILITY_PUBLIC)  // buttons on the lock screen too
                .addAction(0, getString(paused ? R.string.resume : R.string.pause), pause)
                .addAction(0, getString(R.string.stop), stop)
                .build();
    }
}
