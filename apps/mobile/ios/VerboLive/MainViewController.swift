import UIKit
import WebKit

/// Text in the listener's language (Russian phones get Russian).
func L(_ en: String, _ ru: String) -> String {
    (Locale.preferredLanguages.first ?? "").hasPrefix("ru") ? ru : en
}

/// One full-screen WebView, like the Android app (MainActivity.java). Without a church it shows the app's own start
/// page (start.html, shared with Android); with a church it shows that church's own phone page, which hands the
/// sound to `Listener`. Other websites open in Safari.
final class MainViewController: UIViewController, WKNavigationDelegate, WKScriptMessageHandler {
    private var web: WKWebView!
    private var church: String?  // listener address of the church page now open (scheme://host[:port])
    private var pendingLink: URL?
    private let defaults = UserDefaults.standard
    private lazy var startURL: URL = Bundle.main.url(forResource: "start", withExtension: "html")!

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = UIColor { $0.userInterfaceStyle == .dark
            ? UIColor(red: 0.07, green: 0.07, blue: 0.07, alpha: 1) : UIColor(red: 0.984, green: 0.98, blue: 0.969, alpha: 1) }
        let cfg = WKWebViewConfiguration()
        cfg.allowsInlineMediaPlayback = true
        cfg.mediaTypesRequiringUserActionForPlayback = []
        cfg.userContentController.add(WeakHandler(self), name: "verbo")
        web = WKWebView(frame: view.bounds, configuration: cfg)
        web.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        web.isOpaque = false
        web.backgroundColor = .clear
        web.navigationDelegate = self
        #if DEBUG
        if #available(iOS 16.4, *) { web.isInspectable = true }
        #endif
        view.addSubview(web)
        Listener.shared.sink = { [weak self] json in self?.toPage(json) }

        if let link = pendingLink { pendingLink = nil; handleDeepLink(link) }
        else if let last = defaults.string(forKey: "last") { openChurch(last) }
        else { showStart(nil) }
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        UIApplication.shared.isIdleTimerDisabled = true  // reading along: screen stays on
    }

    // MARK: - navigation

    private func origin(_ u: URL?) -> String? {
        guard let u, let host = u.host, !host.isEmpty, let scheme = u.scheme, scheme == "http" || scheme == "https" else { return nil }
        return "\(scheme)://\(host)" + (u.port.map { ":\($0)" } ?? "")
    }

    private func isStart(_ u: URL?) -> Bool { u?.isFileURL == true && u?.lastPathComponent == "start.html" }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        let u = action.request.url
        if isStart(u) || u?.absoluteString == "about:blank" || (church != nil && origin(u) == church) {
            decisionHandler(.allow)
            return
        }
        decisionHandler(.cancel)
        // Only a link the listener tapped leaves the app, and only to a web page (no tel:, sms:, other apps).
        guard let u, action.navigationType == .linkActivated, action.targetFrame?.isMainFrame ?? true else { return }
        if u.scheme == "verbolive" { handleDeepLink(u) }
        else if u.scheme == "https" || u.scheme == "http" { UIApplication.shared.open(u) }
    }

    #if DEBUG
    /// Test aid for the simulator (no screen to tap): launched with SIMCTL_CHILD_VERBO_TEST_START=1, press Start.
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard church != nil, ProcessInfo.processInfo.environment["VERBO_TEST_START"] == "1" else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
            webView.evaluateJavaScript("document.getElementById('start-btn')&&document.getElementById('start-btn').click()")
        }
    }
    #endif

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        if church != nil { showStart("unreachable") }
    }

    /// verbolive://open?url=https://... from the phone page's "Open in the app" button (or a website).
    func handleDeepLink(_ u: URL) {
        guard isViewLoaded else { pendingLink = u; return }
        if web.url == nil { showStart(nil) }
        guard let target = URLComponents(url: u, resolvingAgainstBaseURL: false)?.queryItems?
            .first(where: { $0.name == "url" })?.value else { return }
        guard let base = origin(URL(string: target.contains("://") ? target : "https://" + target)) else { return }
        if recent().contains(base) { check(base); return }
        // Any website or app can send this link: a new address opens only after the listener confirms it.
        let a = UIAlertController(title: L("Open this church?", "Открыть эту церковь?"),
                                  message: L("Open the service at \(URL(string: base)?.host ?? base) in Verbo Live? Only open it if it is your church’s address.",
                                             "Открыть служение по адресу \(URL(string: base)?.host ?? base) в Verbo Live? Открывайте, только если это адрес вашей церкви."),
                                  preferredStyle: .alert)
        a.addAction(UIAlertAction(title: L("Cancel", "Отмена"), style: .cancel))
        a.addAction(UIAlertAction(title: L("Open", "Открыть"), style: .default) { [weak self] _ in self?.check(base) })
        present(a, animated: true)
    }

    // MARK: - churches

    /// Only open addresses that really are a Verbo Live phone page (it answers /healthz with {"ok":true}).
    private func check(_ raw: String) {
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let base = origin(URL(string: text.contains("://") ? text : "https://" + text)),
              let url = URL(string: base + "/healthz") else {
            toStart("error", L("This code is not a Verbo Live service.", "Этот код не от Verbo Live."))
            return
        }
        toStart("busy", "")
        var req = URLRequest(url: url)
        req.timeoutInterval = 6
        URLSession.shared.dataTask(with: req) { [weak self] data, _, err in
            let ok = (data.flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [String: Any])?["ok"] as? Bool == true
            DispatchQueue.main.async {
                guard let self else { return }
                if ok { self.openChurch(base) }
                else if err != nil { self.toStart("error", L("Can't reach the church computer. Is the service on?", "Не удаётся связаться с компьютером церкви. Служение начато?")) }
                else { self.toStart("error", L("This code is not a Verbo Live service.", "Этот код не от Verbo Live.")) }
            }
        }.resume()
    }

    private func openChurch(_ base: String) {
        guard let url = URL(string: base + "/") else { return }
        church = base
        remember(base)
        web.load(URLRequest(url: url))
    }

    private func showStart(_ why: String?) {
        church = nil
        var c = URLComponents(url: startURL, resolvingAgainstBaseURL: false)!
        if let why { c.queryItems = [URLQueryItem(name: "why", value: why)] }
        web.loadFileURL(c.url ?? startURL, allowingReadAccessTo: startURL.deletingLastPathComponent())
    }

    private func recent() -> [String] { defaults.stringArray(forKey: "recent") ?? [] }

    private func remember(_ base: String) {
        let now = [base] + recent().filter { $0 != base }
        defaults.set(Array(now.prefix(6)), forKey: "recent")
        defaults.set(base, forKey: "last")
    }

    private func forget(_ base: String) {
        defaults.set(recent().filter { $0 != base }, forKey: "recent")
        if defaults.string(forKey: "last") == base { defaults.removeObject(forKey: "last") }
    }

    private func scan() {
        let s = ScannerViewController { [weak self] text in self?.check(text) }
        s.modalPresentationStyle = .fullScreen
        present(s, animated: true)
    }

    // MARK: - to the pages

    private func toPage(_ json: String) {
        guard church != nil else { return }
        web.evaluateJavaScript("window.verboNative&&window.verboNative(\(json))")
    }

    private func toStart(_ kind: String, _ text: String) {
        if church != nil {  // a church page is open: never navigate away from it (it may be playing)
            if kind == "error" && !text.isEmpty {
                let a = UIAlertController(title: nil, message: text, preferredStyle: .alert)
                a.addAction(UIAlertAction(title: "OK", style: .default))
                present(a, animated: true)
            }
            return
        }
        let o: [String: Any] = ["kind": kind, "text": text, "recent": recent()]
        guard let d = try? JSONSerialization.data(withJSONObject: o), let s = String(data: d, encoding: .utf8) else { return }
        web.evaluateJavaScript("window.verboStart&&window.verboStart(\(s))")
    }

    /// Messages from the page (a JSON string).
    func userContentController(_ ucc: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? String, let d = body.data(using: .utf8),
              let m = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] else { return }
        let from = message.frameInfo.request.url
        if isStart(from) { fromStart(m) }
        else if let church, message.frameInfo.isMainFrame, origin(from) == church { fromChurch(m, church) }
    }

    private func fromStart(_ m: [String: Any]) {
        switch m["type"] as? String {
        case "hello": toStart("recent", "")
        case "scan": scan()
        case "open": check(m["url"] as? String ?? "")
        case "forget": forget(m["url"] as? String ?? ""); toStart("idle", "")
        default: break
        }
    }

    private func fromChurch(_ m: [String: Any], _ church: String) {
        let l = Listener.shared
        let vol = Float((m["volume"] as? Double) ?? Double(m["volume"] as? Int ?? 1))
        switch m["type"] as? String {
        case "attach": l.attach(church)
        case "start": l.start(mode: m["mode"] as? String ?? "both", volume: vol, muted: m["muted"] as? Bool ?? false)
        case "volume": l.setVolume(vol, muted: m["muted"] as? Bool ?? false)
        case "skip": l.skip()
        case "resume": l.setPaused(false)
        case "switch": switchTo(m["url"] as? String ?? "")
        default: break
        }
    }

    /// Internet → church Wi-Fi ("Connect directly"): only if the direct address really answers.
    private func switchTo(_ raw: String) {
        guard let base = origin(URL(string: raw)), let url = URL(string: base + "/healthz") else { return }
        var req = URLRequest(url: url)
        req.timeoutInterval = 5
        URLSession.shared.dataTask(with: req) { [weak self] _, resp, _ in
            DispatchQueue.main.async {
                if (resp as? HTTPURLResponse)?.statusCode == 200 { self?.openChurch(base) }
                else { self?.toStart("error", L("The direct connection did not work. Staying on the internet.",
                                                 "Прямое подключение не сработало. Остаёмся на интернете.")) }
            }
        }.resume()
    }
}

/// WKUserContentController keeps its handlers strongly: this breaks the cycle.
private final class WeakHandler: NSObject, WKScriptMessageHandler {
    weak var target: WKScriptMessageHandler?
    init(_ t: WKScriptMessageHandler) { target = t }
    func userContentController(_ ucc: WKUserContentController, didReceive message: WKScriptMessage) {
        target?.userContentController(ucc, didReceive: message)
    }
}
