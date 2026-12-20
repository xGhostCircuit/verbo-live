# Changelog

## 0.2.3
- Backup microphone: when the chosen input stops for 3 seconds in a live session, the app uses the backup and goes back by itself.
- A red "MIXER DISCONNECTED" banner on every page while the input is lost.
- Mac: "Mute songs by itself" (Settings, off by default). It finishes the last sentence first.
- "Muted by you" / "Muted: song".
- English → Russian: while a Bible verse is read, the exact Synodal words of the part being read are used.
- Paid AI (Precision), English → Russian: sentences are no longer cut in the middle of a phrase; accidental restarts are said once.
- Phones keep playing with the screen off by default.
- A line with an English word left in it was not spoken; it is translated again, or the word is written in Russian letters.
- Meanings reversed by a misplaced "not"; numbers and Bible book names now agree in Russian («в седьмой главе»).

## 0.2.2
- Audio Studio → Audio output: choose where the translated voice plays, set its volume, play a test sound.
- Paid AI (Precision) without the free local backup: fixed, it produced no words; live words show while the speaker talks.
- Windows: no terminal window for the internet link; automatic input tries the next Windows driver.

## 0.2.1
- Installers carry the Bibles and church-word lists; Windows tested with an NVIDIA card; paid AI starts without the
  local backup.

## 0.2.0 — first public version
- Live interpretation English → Russian and Russian → English, on your own computer (Mac Apple Silicon; Windows
  NVIDIA code only).
- Glossary, exact Bible verses (Synodal, KJV, your own ESV), natural voices, side-by-side Live Studio.
- Phones on the church Wi-Fi (QR code) and over the internet with your own Cloudflare address.
- Optional paid AI: A — GPT-Live voice; B — cloud hearing + Claude/OpenAI translation with the glossary.
- "Free local AI as backup" (Settings → Paid AI & accounts): on by default; switch it off for paid AI only on a
  much smaller computer (no local recognition or translation loaded; Precision keeps this computer's voice).
- The interface says "speaker" instead of "pastor" (anyone can be speaking).
- In-app updates (signed), version shown in Settings.
