// Read-only song monitor helper: float32 16 kHz mono PCM on stdin -> Apple SoundAnalysis labels on stdout (CSV).
import SoundAnalysis
import AVFoundation
import Foundation
setvbuf(stdout, nil, _IOLBF, 0)
class O: NSObject, SNResultsObserving {
  func request(_ r: SNRequest, didProduce x: SNResult) {
    guard let c = x as? SNClassificationResult else { return }
    let d = Dictionary(uniqueKeysWithValues: c.classifications.map{($0.identifier,$0.confidence)})
    let ids = ["speech","singing","choir_singing","music","piano","organ","applause","silence"]
    let top = c.classifications.first?.identifier ?? ""
    print(String(format:"%.2f,", c.timeRange.start.seconds + c.timeRange.duration.seconds) + ids.map{String(format:"%.3f", d[$0] ?? -1)}.joined(separator:",") + "," + top)
  }
}
let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
let an = SNAudioStreamAnalyzer(format: fmt)
let r = try SNClassifySoundRequest(classifierIdentifier: .version1)
r.windowDuration = CMTime(seconds: 3, preferredTimescale: 1000); r.overlapFactor = 0.667
let o = O(); try an.add(r, withObserver: o)
let n = 1600; var pos: AVAudioFramePosition = 0
let h = FileHandle.standardInput
while true {
  let data = h.readData(ofLength: n * 4); if data.isEmpty { break }
  let k = data.count / 4
  let b = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(k))!; b.frameLength = AVAudioFrameCount(k)
  data.withUnsafeBytes { raw in memcpy(b.floatChannelData![0], raw.baseAddress!, k * 4) }
  an.analyze(b, atAudioFramePosition: pos); pos += AVAudioFramePosition(k)
}
an.completeAnalysis()
