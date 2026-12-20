import { TriangleAlert } from "lucide-react";
import { fmtDuration, inputWarning, useLive } from "../lib/live";

/** Owner 2026-12-20: the USB mixer dropped off for 176 s in a service and the app showed little. On every page while
 *  the chosen input is lost or silent; it goes away by itself. */
export default function InputLostBanner() {
  const [state] = useLive();
  const w = inputWarning(state);
  if (!w) return null;
  const backup = {
    in_use: `The backup microphone is in use: ${w.backupName}`,
    starting: "Switching to the backup microphone…",
    missing: "The backup microphone is not available either. Nothing is heard or translated.",
    none: state.session
      ? "No backup microphone is in use. Nothing is heard or translated."
      : "No backup microphone is in use.",
  }[w.backup];
  return (
    <div
      role="alert"
      data-testid="input-lost"
      className="shrink-0 w-full bg-[#c62828] text-white px-5 py-3 flex items-center gap-4"
    >
      <TriangleAlert size={32} className="shrink-0" />
      <div className="min-w-0 flex-1">
        <div className="text-2xl font-bold leading-tight">MIXER DISCONNECTED</div>
        <div className="text-sm font-medium">{`No sound from ${w.name}`}</div>
        <div className="text-sm">Check the mixer's power and USB cable.</div>
        <div className="text-sm">{backup}</div>
      </div>
      {w.seconds !== null && (
        <div className="text-2xl font-bold tabular shrink-0" title="How long the input has been gone">
          {fmtDuration(w.seconds)}
        </div>
      )}
    </div>
  );
}
