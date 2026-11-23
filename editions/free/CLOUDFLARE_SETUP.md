# Let people listen over the internet — step by step

ChurchTranslate works on your **church Wi-Fi with no internet and no account**: Settings → Phones (Wi-Fi) → Let
phones listen. This guide is only for listeners **outside** the building (home, hospital, travel) or phones on
mobile data. It uses Cloudflare Tunnel. A Cloudflare account and tunnel cost nothing; you need a domain name
(about US$10/year) that you move to Cloudflare.

Only the listener page is published. The operator console is never reachable from the internet.

**Time:** about 20 minutes. **You need:** the church computer with ChurchTranslate, internet, an email address.

---

## Quick test first (optional, 1 minute, no account)
1. Settings → **Internet (Cloudflare)** → turn on **Let people listen over the internet**.
2. Tunnel type: **Quick test** → **Save**.
3. Live Studio → Phones shows an **Internet** QR code like `https://random-words.trycloudflare.com`.

Quick test is for trying it only: the address changes every time ChurchTranslate starts (old QR codes stop
working) and Cloudflare allows about 200 phones at once. For services, do the steps below.

## 1. Install cloudflared (Cloudflare's connector)
- **Mac:** open Terminal and run `brew install cloudflared` (needs Homebrew: https://brew.sh).
- **Windows:** open Command Prompt and run `winget install --id Cloudflare.cloudflared`.

Do **not** install it "as a service" — ChurchTranslate starts and stops it itself.

## 2. Create a free Cloudflare account and add your domain
1. Sign up at https://dash.cloudflare.com/sign-up.
2. **Add a domain** (e.g. `your-church.org`), choose the **Free** plan.
3. Cloudflare shows two *nameservers*. At the company where you bought the domain, replace its nameservers with
   these two. Wait until Cloudflare says the domain is **Active** (minutes to a few hours).

## 3. Create the tunnel
1. In Cloudflare: **Networking → Tunnels → Create a tunnel** → type **Cloudflared**.
2. Name it, e.g. `ChurchTranslate`.
3. On the install page choose your computer's system. Find the line
   `cloudflared tunnel run --token eyJ…` and press its **copy** button. **Keep this token private** — it controls
   your tunnel. Do not email it or paste it into chats.
4. In ChurchTranslate: Settings → **Internet (Cloudflare)**:
   - turn on **Let people listen over the internet**;
   - Tunnel type: **Your domain**;
   - **Tunnel token**: paste (the whole copied line is fine) → **Save token**.
5. Back in Cloudflare the tunnel shows **Connected / Healthy** and **Continue** becomes clickable.

## 4. Give it an address
1. Cloudflare: your tunnel → **Routes → Add route → Published application**.
2. **Subdomain:** e.g. `listen` · **Domain:** your domain · **Path:** empty.
3. **Service URL:** `http://127.0.0.1:8780` — type it exactly (with `http://`, and `127.0.0.1`, not
   `localhost`). 8780 is the listener page only. **Never** use 8765 (the operator console).
4. **Add route**.
5. In ChurchTranslate: **Public hostname** = `listen.your-church.org` → **Save**.

## 5. Check
- Live Studio → Phones → **Internet** shows **Online** (green) within a minute.
  - "Can't check from here" right after creating the address: your network's DNS still remembers the address as
    missing. Wait 5–30 minutes; phones on mobile data already work.
- On a phone with **Wi-Fi off** (mobile data), scan the Internet QR code → «Начать слушать». Live Studio shows
  *1 phone* on the Cloudflare path.
- Print the Internet QR code (Full screen, or QR file). It never changes with your own domain.

## Good to know
- **One QR for everyone:** the Internet code works on any network. Phones that open it on the church Wi-Fi are
  offered «Подключиться напрямую» (direct, faster, no internet used). Both codes are shown in Live Studio.
- **Internet down?** Church Wi-Fi listening keeps working; the Internet code comes back by itself.
- **Bandwidth:** each phone listening over the internet uses about 60 kbit/s of the church's *upload* speed
  (100 phones ≈ 6 Mbit/s).
- **Token leaked?** Cloudflare → your tunnel → **Rotate token**, then paste the new one in Settings.
- **Turn off:** Settings → Internet (Cloudflare) → off. Nothing is published any more.
