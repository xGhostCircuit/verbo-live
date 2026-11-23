package com.verbolive.listen;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.mlkit.vision.barcode.common.Barcode;
import com.google.mlkit.vision.codescanner.GmsBarcodeScanner;
import com.google.mlkit.vision.codescanner.GmsBarcodeScannerOptions;
import com.google.mlkit.vision.codescanner.GmsBarcodeScanning;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.IOException;
import java.util.concurrent.TimeUnit;

import okhttp3.Call;
import okhttp3.Callback;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.Response;

/**
 * One full-screen WebView. Without a church it shows the app's own start page (assets/start.html: scan the QR code,
 * type the address, recent churches). With a church it shows that church's own phone page, the same one browsers
 * get, which then hands the sound to {@link ListenService}. Other websites open in the phone's browser.
 */
public class MainActivity extends Activity {
    static final String START = "file:///android_asset/start.html";
    static final String PREFS = "verbolive";

    WebView web;
    SharedPreferences prefs;
    @Nullable String church;  // listener address of the church page now open (scheme://host[:port])
    final OkHttpClient http = new OkHttpClient.Builder().callTimeout(6, TimeUnit.SECONDS).build();

    @Override protected void onCreate(@Nullable Bundle saved) {
        super.onCreate(saved);
        prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);  // reading along: screen stays on
        // test builds only: lets the computer inspect the page (chrome://inspect); never in the release app
        if ((getApplicationInfo().flags & android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0) {
            WebView.setWebContentsDebuggingEnabled(true);
        }
        web = new WebView(this);
        // Android 15+ draws apps under the status and gesture bars. A WebView ignores its own padding, so it sits in
        // a frame that is padded clear of the bars (the bottom buttons were under the gesture bar).
        android.widget.FrameLayout frame = new android.widget.FrameLayout(this);
        frame.addView(web);
        setContentView(frame);
        if (Build.VERSION.SDK_INT >= 30) frame.setOnApplyWindowInsetsListener((v, insets) -> {
            android.graphics.Insets bars = insets.getInsets(android.view.WindowInsets.Type.systemBars()
                    | android.view.WindowInsets.Type.displayCutout());
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return android.view.WindowInsets.CONSUMED;
        });
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        if (Build.VERSION.SDK_INT >= 26) web.setRendererPriorityPolicy(WebView.RENDERER_PRIORITY_IMPORTANT, false);
        web.addJavascriptInterface(new Bridge(), "VerboApp");
        web.setWebChromeClient(new WebChromeClient());
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest r) {
                Uri u = r.getUrl();
                if (allowed(u)) return false;
                if ("verbolive".equals(u.getScheme())) { handleDeepLink(u); return true; }
                // only a tapped link (user gesture) to a web page leaves the app: no tel:, sms:, intent:, other apps
                String sc = u.getScheme();
                if (r.hasGesture() && r.isForMainFrame() && ("https".equals(sc) || "http".equals(sc))) {
                    try { startActivity(new Intent(Intent.ACTION_VIEW, u)); } catch (Exception ignored) { }
                }
                return true;
            }
            @Override public void onReceivedError(WebView v, WebResourceRequest r, WebResourceError e) {
                if (r.isForMainFrame() && church != null) showStart("unreachable");
            }
        });
        ListenService.sink = this::toPage;
        startService(new Intent(this, ListenService.class));

        if (!handleIntent(getIntent())) {
            String last = prefs.getString("last", null);
            if (last != null) openChurch(last); else showStart(null);
        }
    }

    @Override protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleIntent(intent);
    }

    @Override protected void onDestroy() {
        ListenService.sink = null;
        ListenService svc = ListenService.instance;
        if (svc != null) svc.screenGone();
        web.destroy();
        super.onDestroy();
    }

    @SuppressWarnings("deprecation")
    @Override public void onBackPressed() {
        ListenService svc = ListenService.instance;
        if (svc != null && svc.started) { moveTaskToBack(true); return; }  // keep listening in the background
        if (church != null) { showStart(null); return; }
        super.onBackPressed();
    }

    boolean allowed(Uri u) {
        String url = u.toString();
        if (url.startsWith(START)) return true;
        return church != null && church.equals(origin(u));
    }

    boolean handleIntent(Intent intent) {
        if (intent == null || intent.getData() == null) return false;
        handleDeepLink(intent.getData());
        return true;
    }

    /** verbolive://open?url=https://... from the phone page's "Open in the app" button. */
    void handleDeepLink(Uri u) {
        String target = u.getQueryParameter("url");
        if (web.getUrl() == null) showStart(null);  // first launch: messages need a page to show in
        if (target == null) return;
        // Any website or app can send this link: an address the listener has not used before is opened only after
        // they confirm it (security review 2026-11-23). Scanned / typed addresses need no question.
        String base = origin(Uri.parse(target.contains("://") ? target : "https://" + target));
        if (base == null) return;
        if (isRecent(base)) { check(base); return; }
        new android.app.AlertDialog.Builder(this)
                .setTitle(R.string.confirm_title)
                .setMessage(getString(R.string.confirm_text, Uri.parse(base).getHost()))
                .setPositiveButton(R.string.confirm_open, (d, w) -> check(base))
                .setNegativeButton(android.R.string.cancel, null)
                .show();
    }

    boolean isRecent(String base) {
        JSONArray r = recent();
        for (int i = 0; i < r.length(); i++) if (base.equals(r.optString(i))) return true;
        return false;
    }

    // ------------------------------------------------------------------ churches
    @Nullable static String origin(@Nullable Uri u) {
        if (u == null || u.getHost() == null || u.getHost().isEmpty()) return null;
        String scheme = u.getScheme();
        if (!"http".equals(scheme) && !"https".equals(scheme)) return null;
        return scheme + "://" + u.getHost() + (u.getPort() > 0 ? ":" + u.getPort() : "");
    }

    /** Only open addresses that really are a Verbo Live phone page (it answers /healthz with {"ok":true}). */
    void check(String raw) {
        String text = raw.trim();
        if (!text.contains("://")) text = "https://" + text;
        final String base = origin(Uri.parse(text));
        if (base == null) { toStart("error", getString(R.string.not_verbo)); return; }
        toStart("busy", "");
        http.newCall(new Request.Builder().url(base + "/healthz").build()).enqueue(new Callback() {
            @Override public void onFailure(@NonNull Call call, @NonNull java.io.IOException e) {
                runOnUiThread(() -> toStart("error", getString(R.string.cant_reach)));
            }
            @Override public void onResponse(@NonNull Call call, @NonNull Response r) throws IOException {
                boolean ok = false;
                try { ok = r.isSuccessful() && r.body() != null && new JSONObject(r.body().string()).optBoolean("ok"); }
                catch (JSONException ignored) { }
                r.close();
                final boolean good = ok;
                runOnUiThread(() -> {
                    if (good) openChurch(base); else toStart("error", getString(R.string.not_verbo));
                });
            }
        });
    }

    void openChurch(String base) {
        church = base;
        remember(base);
        web.loadUrl(base + "/");
    }

    void showStart(@Nullable String why) {
        church = null;
        web.loadUrl(START + (why != null ? "?why=" + why : ""));
    }

    JSONArray recent() {
        try { return new JSONArray(prefs.getString("recent", "[]")); } catch (JSONException e) { return new JSONArray(); }
    }

    void remember(String base) {
        JSONArray old = recent(), now = new JSONArray();
        now.put(base);
        for (int i = 0; i < old.length() && now.length() < 6; i++) if (!base.equals(old.optString(i))) now.put(old.optString(i));
        prefs.edit().putString("recent", now.toString()).putString("last", base).apply();
    }

    void forget(String base) {
        JSONArray old = recent(), now = new JSONArray();
        for (int i = 0; i < old.length(); i++) if (!base.equals(old.optString(i))) now.put(old.optString(i));
        SharedPreferences.Editor e = prefs.edit().putString("recent", now.toString());
        if (base.equals(prefs.getString("last", null))) e.remove("last");
        e.apply();
    }

    void scan() {
        GmsBarcodeScannerOptions opts = new GmsBarcodeScannerOptions.Builder()
                .setBarcodeFormats(Barcode.FORMAT_QR_CODE).build();
        GmsBarcodeScanner scanner = GmsBarcodeScanning.getClient(this, opts);
        scanner.startScan()
                .addOnSuccessListener(b -> { if (b.getRawValue() != null) check(b.getRawValue()); })
                .addOnFailureListener(e -> toStart("error", e.getLocalizedMessage() != null ? e.getLocalizedMessage() : ""));
    }

    // ------------------------------------------------------------------ to the pages
    void toPage(String json) {
        if (church == null) return;
        web.evaluateJavascript("window.verboNative&&window.verboNative(" + json + ")", null);
    }

    void toStart(String kind, String text) {
        if (church != null) {  // a church page is open: never navigate away from it (it may be playing)
            if ("error".equals(kind) && !text.isEmpty()) Toast.makeText(this, text, Toast.LENGTH_LONG).show();
            return;
        }
        JSONObject o = new JSONObject();
        try { o.put("kind", kind); o.put("text", text); o.put("recent", recent()); } catch (JSONException ignored) { }
        web.evaluateJavascript("window.verboStart&&window.verboStart(" + o + ")", null);
    }

    void askNotifications() {
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS}, 1);
        }
    }

    /** Messages from the page (JSON). Runs on a WebView thread: everything is passed to the main thread. */
    final class Bridge {
        @JavascriptInterface public void post(String json) {
            runOnUiThread(() -> {
                JSONObject m;
                try { m = new JSONObject(json); } catch (JSONException e) { return; }
                String url = web.getUrl() != null ? web.getUrl() : "";
                if (url.startsWith(START)) fromStart(m); else if (church != null && church.equals(origin(Uri.parse(url)))) fromChurch(m);
            });
        }
    }

    void fromStart(JSONObject m) {
        switch (m.optString("type")) {
            case "hello": toStart("recent", ""); break;
            case "scan": scan(); break;
            case "open": check(m.optString("url")); break;
            case "forget": forget(m.optString("url")); toStart("idle", ""); break;
            default: break;
        }
    }

    void fromChurch(JSONObject m) {
        ListenService svc = ListenService.get(this);
        if (svc == null) {  // the service is starting: try again in a moment
            web.postDelayed(() -> fromChurch(m), 150);
            return;
        }
        switch (m.optString("type")) {
            case "attach": svc.attach(church); break;
            case "start":
                askNotifications();
                svc.start(m.optString("mode", "both"), (float) m.optDouble("volume", 1), m.optBoolean("muted"));
                break;
            case "volume": svc.setVolume((float) m.optDouble("volume", 1), m.optBoolean("muted")); break;
            case "skip": svc.skip(); break;
            case "resume": svc.setPaused(false); break;
            case "switch": switchTo(m.optString("url")); break;
            default: break;
        }
    }

    /** Internet → church Wi-Fi ("Connect directly"): only if the direct address really answers. */
    void switchTo(String raw) {
        final String base = origin(Uri.parse(raw));
        if (base == null) return;
        http.newCall(new Request.Builder().url(base + "/healthz").build()).enqueue(new Callback() {
            @Override public void onFailure(@NonNull Call call, @NonNull IOException e) {
                runOnUiThread(() -> Toast.makeText(MainActivity.this, R.string.direct_failed, Toast.LENGTH_LONG).show());
            }
            @Override public void onResponse(@NonNull Call call, @NonNull Response r) {
                boolean ok = r.isSuccessful();
                r.close();
                runOnUiThread(() -> {
                    if (ok) openChurch(base);
                    else Toast.makeText(MainActivity.this, R.string.direct_failed, Toast.LENGTH_LONG).show();
                });
            }
        });
    }
}
