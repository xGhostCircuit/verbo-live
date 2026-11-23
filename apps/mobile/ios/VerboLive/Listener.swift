import AVFoundation
import Foundation
import MediaPlayer

/// Keeps the connection to the church computer and plays the interpretation, also with the screen locked.
/// Same audio rules as the phone page (listen.js onSpeak/playNext) and the Android app (ListenService.java):
/// each sentence once, in order, never overlapping, PLAY_DELAY after the church voice began it, a little faster
/// only when really behind. Everything runs on the main thread.
///
/// iPhone detail: iOS suspends an app as soon as its sound stops, and between sentences there is silence. While
/// listening, a looping silent sound keeps the audio session playing, so the connection and timers keep running
/// with the screen locked (this is why the app is not for the App Store; it is installed with SideStore/AltStore).
final class Listener: NSObject, URLSessionWebSocketDelegate, AVAudioPlayerDelegate {
    static let shared = Listener()

    /// Events for the page (MainViewController's WebView); nil when no church page is open.
    var sink: ((String) -> Void)?

    // same numbers as listen.js
    static let playDelay: TimeInterval = 4.0
    static let readyWait: TimeInterval = 4.0
    static let catchUpRate: Float = 1.15
    static let watchdog: TimeInterval = 25.0  // the server pings every 10 s

    private var http: URLSession!
    private var ws: URLSessionWebSocketTask?
    private var generation = 0
    private(set) var base: String?

    private(set) var started = false
    private(set) var paused = false
    private var muted = false
    private var mode = "both"
    private var volume: Float = 1
    private var seq = -1
    private var retry = 0
    private var sessionId: String?
    private var sessionName: String?
    private var lastMessage = Date()
    private var hello: String?
    private var connKind = "wait", connKey = "connecting"

    private final class Clip {
        let key: String, id: String, url: URL
        let due: Date
        var data: Data?
        var readyDone = false, readyWait = false, done = false
        init(key: String, id: String, url: URL, due: Date) { self.key = key; self.id = id; self.url = url; self.due = due }
    }
    private var queue: [Clip] = []
    private var current: Clip?
    private var player: AVAudioPlayer?
    private var silence: AVAudioPlayer?
    private var played = Set<String>()
    private var playedOrder: [String] = []
    private var dueScheduled = false

    override init() {
        super.init()
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 10
        cfg.waitsForConnectivity = false
        http = URLSession(configuration: cfg, delegate: self, delegateQueue: .main)
        let nc = NotificationCenter.default
        nc.addObserver(self, selector: #selector(interrupted(_:)), name: AVAudioSession.interruptionNotification, object: nil)
        nc.addObserver(self, selector: #selector(routeChanged(_:)), name: AVAudioSession.routeChangeNotification, object: nil)
        let rc = MPRemoteCommandCenter.shared()
        rc.playCommand.addTarget { [weak self] _ in self?.setPaused(false); return .success }
        rc.pauseCommand.addTarget { [weak self] _ in self?.setPaused(true); return .success }
        rc.togglePlayPauseCommand.addTarget { [weak self] _ in
            guard let self else { return .commandFailed }
            self.setPaused(!self.paused)
            return .success
        }
        [rc.nextTrackCommand, rc.previousTrackCommand, rc.skipForwardCommand, rc.skipBackwardCommand,
         rc.seekForwardCommand, rc.seekBackwardCommand, rc.changePlaybackPositionCommand].forEach { $0.isEnabled = false }
    }

    // MARK: - from the page

    /// The church page opened (or reloaded): connect if needed and tell it where things are.
    func attach(_ churchBase: String) {
        if churchBase != base {
            clearQueue()
            stopCurrent()
            base = churchBase
            sessionId = nil
            seq = -1
            hello = nil
            reconnect(after: 0)
        }
        emit("_conn", ["kind": connKind, "key": connKey])
        if let hello { sink?(hello) }
        if ws != nil && sessionId != nil { resync() }
        emit("_started", ["started": started, "mode": mode])
        emitAudio(withNow: true)
        emit("_paused", ["paused": paused])
    }

    func start(mode: String, volume: Float, muted: Bool) {
        self.mode = mode
        self.volume = volume
        self.muted = muted
        started = true
        paused = false
        applyVolume()
        if mode != "text" { keepAwake(true) }
        emit("_started", ["started": true, "mode": mode])
        updateNowPlaying()
    }

    func setVolume(_ v: Float, muted m: Bool) { volume = v; muted = m; applyVolume() }

    /// "Back to live": keep only the newest waiting sentence (the text of skipped ones stays on screen).
    func skip() {
        let last = queue.popLast()
        clearQueue()
        if let last { queue.append(last) }
        stopCurrent()
        playNext()
    }

    func setPaused(_ p: Bool) {
        paused = p
        if p { clearQueue(); stopCurrent() }
        emit("_paused", ["paused": p])
        emitAudio(withNow: false)
        updateNowPlaying()
    }

    func stopListening() {
        started = false
        paused = false
        clearQueue()
        stopCurrent()
        keepAwake(false)
        emit("_started", ["started": false, "mode": mode])
        emitAudio(withNow: true)
    }

    // MARK: - connection

    private func reconnect(after delay: TimeInterval) {
        disconnect()
        let gen = generation
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) { [weak self] in
            guard let self, gen == self.generation else { return }
            self.connect()
        }
    }

    private func disconnect() {
        generation += 1
        ws?.cancel(with: .goingAway, reason: nil)
        ws = nil
    }

    private func connect() {
        guard let base else { return }
        generation += 1
        let gen = generation
        var s = base.replacingOccurrences(of: "^http", with: "ws", options: .regularExpression) + "/ws"
        if let sid = sessionId {
            var allowed = CharacterSet.alphanumerics
            allowed.insert(charactersIn: "-._~")
            s += "?after=\(seq)&session=" + (sid.addingPercentEncoding(withAllowedCharacters: allowed) ?? sid)
        }
        guard let url = URL(string: s) else { return }
        setConn("wait", retry > 0 ? "reconnecting" : "connecting")
        lastMessage = Date()
        let task = http.webSocketTask(with: url)
        ws = task
        task.resume()
        receive(task, gen)
        watch(gen)
    }

    private func watch(_ gen: Int) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 5) { [weak self] in
            guard let self, gen == self.generation else { return }
            if Date().timeIntervalSince(self.lastMessage) > Self.watchdog { self.lost(); return }
            self.watch(gen)
        }
    }

    private func receive(_ task: URLSessionWebSocketTask, _ gen: Int) {
        task.receive { [weak self] result in
            DispatchQueue.main.async {
                guard let self, gen == self.generation else { return }
                switch result {
                case .success(.string(let text)):
                    self.handle(text)
                    self.receive(task, gen)
                case .success:
                    self.receive(task, gen)
                case .failure:
                    self.lost()
                }
            }
        }
    }

    func urlSession(_ session: URLSession, webSocketTask: URLSessionWebSocketTask, didOpenWithProtocol protocol: String?) {
        guard webSocketTask === ws else { return }
        retry = 0
        setConn("ok", "online")
    }

    private func lost() {
        setConn("bad", "offline")
        let wait = min(10.0, pow(2.0, Double(min(retry, 4))))
        retry += 1
        reconnect(after: wait)
    }

    private func handle(_ text: String) {
        lastMessage = Date()
        guard let raw = text.data(using: .utf8),
              let ev = (try? JSONSerialization.jsonObject(with: raw)) as? [String: Any] else { return }
        if let s = ev["seq"] as? Int { seq = max(seq, s) }
        let d = ev["data"] as? [String: Any]
        switch ev["type"] as? String ?? "" {
        case "ping":
            if let t = ev["t"] as? Double { ws?.send(.string("{\"type\":\"pong\",\"t\":\(t)}")) { _ in } }
            return  // the page doesn't need it
        case "hello":
            hello = text
        case "snapshot":
            let s = d?["session"] as? [String: Any]
            sessionId = s?["id"] as? String
            sessionName = s?["name"] as? String
            if let n = d?["seq"] as? Int { seq = n }
            updateNowPlaying()
        case "session":
            if let id = d?["id"] as? String {
                if id != sessionId { clearQueue() }
                sessionId = id
                sessionName = d?["name"] as? String
                updateNowPlaying()
            }
        case "speak":
            if let d { onSpeak(ev["seq"] as? Int ?? -1, d) }
            return  // the app plays it; the page only hears what is playing (_audio)
        case "stop":
            if let id = d?["id"] as? String, id == current?.id { stopCurrent(); playNext() }
            return
        default:
            break
        }
        sink?(text)
    }

    /// A reloaded page gets a fresh copy of the text (same data as the server's own "snapshot").
    private func resync() {
        guard let base, let url = URL(string: base + "/api/state") else { return }
        let gen = generation
        http.dataTask(with: url) { [weak self] data, resp, _ in
            DispatchQueue.main.async {
                guard let self, gen == self.generation, let data, (resp as? HTTPURLResponse)?.statusCode == 200,
                      let body = String(data: data, encoding: .utf8) else { return }
                self.sink?("{\"type\":\"snapshot\",\"seq\":\(self.seq),\"data\":\(body)}")
            }
        }.resume()
    }

    private func setConn(_ kind: String, _ key: String) {
        connKind = kind
        connKey = key
        emit("_conn", ["kind": kind, "key": key])
    }

    // MARK: - audio (listen.js onSpeak / playNext)

    private func onSpeak(_ evSeq: Int, _ d: [String: Any]) {
        let audio = d["audio"] as? String ?? ""
        let key = audio.isEmpty ? String(evSeq) : audio
        guard started, !paused, mode != "text", !audio.isEmpty, !played.contains(key),
              let base, let baseURL = URL(string: base),
              let url = URL(string: audio, relativeTo: baseURL)?.absoluteURL,
              url.host == baseURL.host else { return }  // clips only from the church computer itself
        played.insert(key)
        playedOrder.append(key)
        if playedOrder.count > 3000 { played.remove(playedOrder.removeFirst()) }
        let age = (d["age_ms"] as? Double) ?? Double(d["age_ms"] as? Int ?? -1)
        let due = age > 1000 ? Date().addingTimeInterval(-age / 1000 + Self.playDelay) : Date()
        let c = Clip(key: key, id: d["id"] as? String ?? "", url: url, due: due)
        queue.append(c)
        download(c)
        playNext()
    }

    /// Download while the previous sentence plays, so the next one starts at once (live 2026-11-18).
    private func download(_ c: Clip) {
        http.dataTask(with: c.url) { [weak self] data, resp, _ in
            DispatchQueue.main.async {
                guard let self, !c.done else { return }
                if (resp as? HTTPURLResponse)?.statusCode == 200 { c.data = data }
                c.readyDone = true
                if self.queue.first === c { self.playNext() }
            }
        }.resume()
    }

    private func playNext() {
        emitAudio(withNow: false)
        guard current == nil, !paused, let head = queue.first else { return }
        let wait = head.due.timeIntervalSinceNow
        if wait > 0.03 {
            if !dueScheduled {
                dueScheduled = true
                DispatchQueue.main.asyncAfter(deadline: .now() + wait) { [weak self] in
                    self?.dueScheduled = false
                    self?.playNext()
                }
            }
            return
        }
        if head.data == nil && !head.readyDone {
            if !head.readyWait {
                head.readyWait = true
                DispatchQueue.main.asyncAfter(deadline: .now() + Self.readyWait) { [weak self] in
                    if !head.readyDone { head.readyDone = true; self?.playNext() }
                }
            }
            return
        }
        queue.removeFirst()
        current = head
        guard let data = head.data, let p = try? AVAudioPlayer(data: data) else {  // download failed: skip it
            finishCurrent()
            return
        }
        let next = queue.first
        p.enableRate = true
        p.rate = next != nil && Date() > next!.due.addingTimeInterval(2) ? Self.catchUpRate : 1  // only when really behind
        p.delegate = self
        player = p
        applyVolume()
        p.play()
        emitAudio(withNow: true)
    }

    func audioPlayerDidFinishPlaying(_ p: AVAudioPlayer, successfully flag: Bool) {
        if p === player { finishCurrent() }
    }

    func audioPlayerDecodeErrorDidOccur(_ p: AVAudioPlayer, error: Error?) {
        if p === player { finishCurrent() }
    }

    private func finishCurrent() {
        guard let c = current else { return }
        c.done = true
        c.data = nil
        current = nil
        player = nil
        playNext()
        emitAudio(withNow: true)
    }

    private func stopCurrent() {
        if let c = current { c.done = true; c.data = nil; current = nil }
        player?.stop()
        player = nil
    }

    private func clearQueue() {
        for c in queue { c.done = true; c.data = nil }
        queue.removeAll()
    }

    private func applyVolume() { player?.volume = muted ? 0 : volume }

    // MARK: - keep running with the screen locked

    private func keepAwake(_ on: Bool) {
        let s = AVAudioSession.sharedInstance()
        if on {
            try? s.setCategory(.playback, mode: .spokenAudio, options: [])
            try? s.setActive(true)
            if silence == nil, let p = try? AVAudioPlayer(data: Self.silentWav()) {
                p.numberOfLoops = -1
                p.volume = 1  // the samples are silent; a playing sound keeps iOS from suspending the app
                silence = p
            }
            silence?.play()
        } else {
            silence?.stop()
            try? s.setActive(false, options: .notifyOthersOnDeactivation)
            MPNowPlayingInfoCenter.default().nowPlayingInfo = nil
        }
    }

    @objc private func interrupted(_ n: Notification) {
        guard started, let raw = n.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
              let type = AVAudioSession.InterruptionType(rawValue: raw) else { return }
        if type == .began { setPaused(true); return }
        let opts = AVAudioSession.InterruptionOptions(rawValue: n.userInfo?[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0)
        if opts.contains(.shouldResume) {  // a phone call ended
            try? AVAudioSession.sharedInstance().setActive(true)
            silence?.play()
            setPaused(false)
        }
    }

    @objc private func routeChanged(_ n: Notification) {
        // headphones unplugged: pause instead of playing on the loudspeaker in church
        guard started, let raw = n.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt,
              AVAudioSession.RouteChangeReason(rawValue: raw) == .oldDeviceUnavailable else { return }
        DispatchQueue.main.async { self.setPaused(true) }
    }

    private func updateNowPlaying() {
        guard started else { return }
        MPNowPlayingInfoCenter.default().nowPlayingInfo = [
            MPMediaItemPropertyTitle: sessionName ?? "Verbo Live",
            MPMediaItemPropertyArtist: "Verbo Live",
            MPNowPlayingInfoPropertyPlaybackRate: paused ? 0.0 : 1.0,
            MPNowPlayingInfoPropertyIsLiveStream: true,
        ]
    }

    /// 1 s of silence, 8 kHz 16-bit mono WAV.
    private static func silentWav() -> Data {
        let rate: UInt32 = 8000, samples = Int(rate)
        var d = Data()
        func u32(_ v: UInt32) { var x = v.littleEndian; d.append(Data(bytes: &x, count: 4)) }
        func u16(_ v: UInt16) { var x = v.littleEndian; d.append(Data(bytes: &x, count: 2)) }
        d.append("RIFF".data(using: .ascii)!); u32(UInt32(36 + samples * 2)); d.append("WAVE".data(using: .ascii)!)
        d.append("fmt ".data(using: .ascii)!); u32(16); u16(1); u16(1); u32(rate); u32(rate * 2); u16(2); u16(16)
        d.append("data".data(using: .ascii)!); u32(UInt32(samples * 2)); d.append(Data(count: samples * 2))
        return d
    }

    // MARK: - to the page

    private func emitAudio(withNow: Bool) {
        var o: [String: Any] = ["busy": current != nil || !queue.isEmpty, "queue": queue.count]
        if withNow { o["now"] = current?.id ?? NSNull() }
        emit("_audio", o)
    }

    private func emit(_ type: String, _ data: [String: Any]) {
        guard let sink, let json = try? JSONSerialization.data(withJSONObject: ["type": type, "data": data]),
              let s = String(data: json, encoding: .utf8) else { return }
        sink(s)
    }
}
