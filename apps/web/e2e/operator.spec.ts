import { expect, test } from "@playwright/test";
import { dirname, join, resolve } from "node:path";
import { mkdirSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";

const TOKEN = "e2e-token";
const FIXTURE_RU = resolve(
  dirname(fileURLToPath(import.meta.url)),
  "../../../backend/tests/fixtures/synthetic_sermon_ru_16k.wav",
);
const FIXTURE = resolve(
  dirname(fileURLToPath(import.meta.url)),
  "../../../backend/tests/fixtures/synthetic_sermon_16k.wav",
);

test("console refuses to open without the launcher token", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Open ChurchTranslate from the launcher")).toBeVisible();
});

test("navigation reaches every working section and the engine is connected", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await expect(page.getByText("Engine connected")).toBeVisible();
  for (const [nav, marker] of [
    ["Audio Studio", "Audio devices"],
    ["Sessions", "Session history"],
    ["Bible", "Look up a reference"],
    ["Glossary", "Church glossary"],
    ["Translation Review", "Your correct translation"],
    ["Hardware", "Recommended AI models for this computer"],
    ["Models", "Ready without internet?"],
    ["Settings", "Interpretation direction"],
    ["Live Studio", "English transcript"],
  ] as const) {
    await page.getByRole("button", { name: new RegExp(`^${nav}`) }).click();
    await expect(page.getByText(marker).first()).toBeVisible();
  }
  // token was removed from the address bar after login
  expect(page.url()).not.toContain(TOKEN);
});

test("QR code button in the top bar opens the phones QR window on any page", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await expect(page.getByText("Engine connected")).toBeVisible();
  await page.getByRole("button", { name: /^Glossary/ }).click();
  await page.getByTestId("qr-open").click();
  const dialog = page.getByRole("dialog", { name: "Phones QR code" });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByText("Phones", { exact: true })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await page.getByTestId("qr-open").click();
  await dialog.getByRole("button", { name: "Close" }).click();
  await expect(dialog).toBeHidden();
});

test("settings save, persist across reload, and reject invalid values", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Settings/ }).click();
  await page.getByRole("button", { name: "General", exact: true }).click();
  const name = page.locator("input").nth(1);
  await name.fill("Wednesday Bible Study");
  await page.getByRole("button", { name: "Save" }).click();
  await expect(page.getByText("Unsaved changes")).toBeHidden();
  await page.reload();
  await page.getByRole("button", { name: /^Settings/ }).click();
  await page.getByRole("button", { name: "General", exact: true }).click();
  await expect(page.locator("input").nth(1)).toHaveValue("Wednesday Bible Study");

  await page.getByRole("button", { name: "Network", exact: true }).click();
  await page.locator("textarea").fill("not-a-target");
  await page.getByRole("button", { name: "Save" }).click();
  await expect(page.getByText(/must look like host:port/)).toBeVisible();
});

test("replay a recording, see the transcript, then correct it in Sessions", async ({ page }) => {
  test.setTimeout(300_000);
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("radio", { name: "Replay recording" }).click();
  await page.getByLabel("Recording path").fill(FIXTURE);
  await page.getByLabel("Real-time pace").click(); // fast, deterministic replay
  await page.getByLabel("Session name").fill("E2E replay");
  await page.getByRole("button", { name: /Start session/ }).click();
  await expect(page.getByText("only begotten Son")).toBeVisible({ timeout: 90_000 });
  await expect(page.getByText("Not live")).toBeVisible({ timeout: 180_000 }); // file ended, translations drained
  // Real local translation (no fixture): the Russian panel shows Cyrillic text for the sermon.
  const russian = page.locator('[lang="ru"]').first();
  await expect(russian).toContainText(/[А-Яа-яЁё]{4,}/, { timeout: 60_000 });
  await expect(page.getByText("перевод…")).toHaveCount(0); // nothing left pending
  await page.screenshot({ path: "test-results/live-studio-russian.png" });

  await page.getByRole("button", { name: /^Sessions/ }).click();
  await page.getByRole("button", { name: /E2E replay/ }).click();
  const first = page.getByText(/For God so loved the world/).first();
  await first.hover();
  await page.getByRole("button", { name: "Correct this sentence" }).first().click();
  await page
    .getByLabel("Corrected text")
    .fill("For God so loved the world, that He gave His only begotten Son.");
  await page.getByLabel("Reason for correction").fill("capitalize divine pronouns");
  await page.getByRole("button", { name: "Save correction" }).click();
  await expect(page.getByText("corrected")).toBeVisible();
  await expect(page.getByText("that He gave His only begotten Son.")).toBeVisible();

  await page.getByRole("radio", { name: "Русский" }).click();
  await expect(page.locator('[lang="ru"]').first()).toContainText(/[А-Яа-яЁё]{4,}/);
});

test("hardware page recommends models and applies the recommendation", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Hardware/ }).click();
  await expect(page.getByText("Recommended AI models for this computer")).toBeVisible();
  await page.getByRole("button", { name: "Use recommended" }).click();
  await expect(page.getByText("Using recommended")).toBeVisible();
  await expect(page.getByText("In use").first()).toBeVisible();
  await page.screenshot({ path: "test-results/hardware-recommendation.png" });
  await page.getByRole("button", { name: /^Translation Review/ }).click();
  await expect(page.getByText("Sentence 1 of 74")).toBeVisible();
  await page.screenshot({ path: "test-results/translation-review.png" });
});

test("Bible Library converts English numbering and shows the Synodal text", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Bible/ }).click();
  await page.getByLabel("English Bible reference").fill("Psalm 68:1");
  await page.getByRole("button", { name: "Look up" }).click();
  await expect(page.getByText("Псалом 67:2", { exact: true })).toBeVisible();
  await expect(page.getByText("numbering differs")).toBeVisible();
  await expect(page.getByText(/Да восстанет Бог, и расточатся враги Его/)).toBeVisible();
  await page.getByLabel("Search Russian Bible text").fill("Пастырь мой");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.getByText("Пс 22:1")).toBeVisible();
});

test("Glossary: add a term, delete it, restore it from history", async ({ page }) => {
  page.on("dialog", (d) => void d.accept());
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Glossary/ }).click();
  await expect(page.getByRole("cell", { name: "grace", exact: true })).toBeVisible(); // starter terms
  await page.getByRole("button", { name: "Add term" }).click();
  const form = page.getByRole("form", { name: "Add term" });
  await form.getByLabel("English").fill("Lord's Supper");
  await form.getByLabel("Russian").fill("Вечеря Господня");
  await form.getByRole("button", { name: "Add to glossary" }).click();
  await expect(page.getByText("The translator uses it from the next sentence")).toBeVisible();
  await expect(page.getByRole("cell", { name: "Lord's Supper", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Delete Lord's Supper" }).click();
  await expect(page.getByRole("cell", { name: "Lord's Supper", exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "Show" }).click();
  await page.getByRole("button", { name: /^Restore version 2$/ }).click();
  await expect(page.getByRole("cell", { name: "Lord's Supper", exact: true })).toBeVisible();
  await expect(page.getByText(/Restored version 2/).first()).toBeVisible();
});

test("Glossary: the Russian → English glossary is separate, matches Russian word forms, keeps history", async ({
  page,
}) => {
  page.on("dialog", (d) => void d.accept());
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Glossary/ }).click();
  await page.getByRole("radio", { name: "Russian → English" }).click();
  await expect(page.getByRole("heading", { name: "Church glossary · Russian → English" })).toBeVisible();
  await expect(page.getByRole("cell", { name: "Благодать", exact: true })).toBeVisible(); // owner's §19 terms
  await page.getByLabel("Sentence to test").fill("Мы спасены по благодати через веру.");
  await page.getByRole("button", { name: "Test", exact: true }).click();
  const found = page.getByRole("list", { name: "Terms found" });
  await expect(found.getByText("grace")).toBeVisible();
  await expect(found.getByText("faith")).toBeVisible();
  await page.getByRole("button", { name: "Add term" }).click();
  const form = page.getByRole("form", { name: "Add term" });
  await form.getByLabel("Russian").fill("Лоза");
  await form.getByLabel("English").fill("the vine");
  await form.getByRole("button", { name: "Add to glossary" }).click();
  await expect(page.getByText("Added «Лоза»")).toBeVisible();
  await page.getByRole("button", { name: "Show" }).click();
  await expect(page.getByText("Added «Лоза» = the vine")).toBeVisible();
  await page.getByRole("radio", { name: "English → Russian" }).click();
  await expect(page.getByRole("cell", { name: "grace", exact: true })).toBeVisible();
  await expect(page.getByRole("cell", { name: "Лоза", exact: true })).toHaveCount(0); // English → Russian untouched
});

test("Voice: list Russian voices, preview one (real Silero), turn the voice on", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Settings/ }).click();
  await page
    .getByRole("navigation", { name: "Settings sections" })
    .getByRole("button", { name: "Voice" })
    .click();
  await page.getByRole("button", { name: "Russian voice" }).click(); // click-to-open list (owner 2026-11-14)
  await expect(page.getByText("Айдар (Silero)")).toBeVisible();
  await expect(page.getByText("Recommended").first()).toBeVisible();
  const preview = page.getByRole("button", { name: "Preview Айдар (Silero)" });
  const res = page.waitForResponse((r) => r.url().endsWith("/api/speech/preview"));
  await preview.click();
  expect((await res).status()).toBe(200);
  await page.getByRole("switch", { name: "Speak Russian aloud" }).click();
  await page.getByRole("button", { name: "Save" }).click();
  await page.getByRole("button", { name: /^Live Studio/ }).click();
  await expect(page.getByText("Silent — waiting for the next translation")).toBeVisible({ timeout: 30_000 });
  await page.getByRole("button", { name: "Pause" }).click();
  await expect(page.getByRole("button", { name: "Resume" })).toBeVisible();
});

test("Phones: a phone on the Wi-Fi page gets the Russian text and the voice (synthetic sermon fixture)", async ({
  page,
  context,
}) => {
  test.setTimeout(300_000);
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Settings/ }).click();
  const nav = page.getByRole("navigation", { name: "Settings sections" });
  await nav.getByRole("button", { name: "Phones (Wi-Fi)" }).click();
  await page.getByRole("switch", { name: "Let phones listen" }).click();
  await page.getByRole("spinbutton").first().fill("8798");
  await page.getByRole("button", { name: "Save" }).click();
  await nav.getByRole("button", { name: "Voice" }).click();
  await page.getByRole("button", { name: "Russian voice" }).click();
  await page.getByRole("radio", { name: "Ксения (Silero)" }).click();
  await expect(page.getByRole("dialog", { name: "Russian voice" })).toHaveCount(0); // choosing closes the list
  const speak = page.getByRole("switch", { name: "Speak Russian aloud" });
  if ((await speak.getAttribute("aria-checked")) !== "true") await speak.click();
  await page.getByRole("button", { name: "Save" }).click();
  // phones only, no sound in CI (the "Play on this computer" switch left the screen in 8e5d8c7; the setting stays)
  await page.request.patch("/api/settings", {
    headers: { "x-operator-token": TOKEN },
    data: { speech: { local_playback: false } },
  });

  await page.getByRole("button", { name: /^Live Studio/ }).click();
  await page.getByTestId("qr-open").click(); // the QR codes live only behind the top-bar button
  await expect(page.getByTestId("listener-url")).toContainText(":8798/");
  await expect(page.getByAltText(/QR code for/)).toBeVisible();
  await page.keyboard.press("Escape");

  const phone = await context.newPage();
  await phone.setViewportSize({ width: 390, height: 844 });
  await phone.goto("http://127.0.0.1:8798/");
  await expect(phone.getByText("Используйте наушники")).toBeVisible();
  await phone.getByRole("button", { name: "Начать слушать" }).click();
  await expect(phone.getByText("На связи")).toBeVisible();
  await page.getByTestId("qr-open").click(); // the listener count is in the QR window
  await expect(page.getByText("1 listening")).toBeVisible({ timeout: 10_000 });
  await page.keyboard.press("Escape");

  await page.getByRole("radio", { name: "Replay recording" }).click();
  await page.getByLabel("Recording path").fill(FIXTURE);
  await page.getByLabel("Real-time pace").click();
  await page.getByLabel("Session name").fill("Phone test");
  await page.getByRole("button", { name: /Start session/ }).click();

  await expect(phone.locator("#session-name")).toHaveText("Phone test", { timeout: 60_000 });
  await expect(phone.locator("#lines li").first()).toContainText(/[А-Яа-яЁё]{4,}/, { timeout: 180_000 });
  // The phone plays the same sentence audio the church voice speaks.
  await expect
    .poll(() => phone.locator("#player").evaluate((a: HTMLAudioElement) => a.currentSrc), {
      timeout: 120_000,
    })
    .toMatch(/^blob:|\/audio\/\d+-[0-9a-f]{8}\.mp3$/); // phones play each downloaded sentence from memory (blob:)
  await expect(phone.locator("#lines li.now")).toHaveCount(1, { timeout: 30_000 });
  await phone.screenshot({ path: "test-results/phone-listener.png" });
  // Operator routes are not reachable on the phone port.
  expect((await phone.request.get("http://127.0.0.1:8798/api/settings")).status()).toBe(404);
});

test("Phones: Russian → English phones get an English page, English text and the English voice (synthetic Russian fixture)", async ({
  page,
  context,
}) => {
  test.setTimeout(300_000);
  const H = { "x-operator-token": TOKEN };
  await page.request.post("/api/session/stop", { headers: H });
  // Same settings the operator sets in the UI; the screens themselves are covered by the tests above.
  const patch = {
    languages: { direction: "ru-en" },
    listener: { enabled: true, port: 8797, show_english: true },
    speech: { enabled: true, english_voice: "piper-en-lessac", local_playback: false },
  };
  expect((await page.request.patch("/api/settings", { headers: H, data: patch })).status()).toBe(200);
  test.info().annotations.push({ type: "cleanup", description: "settings reset in afterEach" });
  await page.goto(`/#token=${TOKEN}`);
  await expect(page.getByRole("heading", { name: "English voice" })).toBeVisible();

  const phone = await context.newPage();
  await phone.setViewportSize({ width: 390, height: 844 });
  await phone.goto("http://127.0.0.1:8797/");
  await phone.getByRole("button", { name: "Начать слушать" }).click(); // before a session the page is still Russian

  await page.getByRole("radio", { name: "Replay recording" }).click();
  await page.getByLabel("Recording path").fill(FIXTURE_RU);
  await page.getByLabel("Real-time pace").click();
  await page.getByLabel("Session name").fill("Sunday service");
  await page.getByRole("button", { name: /Start session/ }).click();

  await expect(phone.locator("html")).toHaveAttribute("lang", "en", { timeout: 60_000 });
  await expect(phone.getByText("Connected")).toBeVisible();
  await expect(phone.locator("#path")).toHaveText("Church Wi‑Fi");
  await expect(phone.locator("#lines li").first()).toContainText(/\b(God|grace|Romans|friends)\b/i, {
    timeout: 180_000,
  });
  await phone.getByRole("button", { name: "RU" }).click(); // the pastor's Russian under the English
  await expect(phone.locator("#lines li .en").first()).toContainText(/[А-Яа-яЁё]{4,}/);
  await expect
    .poll(() => phone.locator("#player").evaluate((a: HTMLAudioElement) => a.currentSrc), {
      timeout: 120_000,
    })
    .toMatch(/^blob:|\/audio\/\d+-[0-9a-f]{8}\.mp3$/); // the English voice reaches the phone
  await phone.screenshot({ path: "test-results/phone-listener-en.png" });
});

test.afterEach(async ({ page }, info) => {
  // the Russian → English phone test changes the direction: always put English → Russian back, even after a failure
  if (!info.annotations.some((a) => a.type === "cleanup")) return;
  const H = { "x-operator-token": TOKEN };
  await page.request.post("/api/session/stop", { headers: H });
  await page.request.patch("/api/settings", {
    headers: H,
    data: { languages: { direction: "en-ru" }, listener: { enabled: false }, speech: { enabled: false } },
  });
});

test("Models page lists every download with status and license, and never downloads by itself", async ({
  page,
}) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Models/ }).click();
  await expect(page.getByText("Speech recognition (English)", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("Translation (English → Russian)", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("Russian voices", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("Silero v5 Russian voices", { exact: true }).first()).toBeVisible();
  await expect(page.getByText(/License: CC BY-NC-SA 4.0/).first()).toBeVisible();
  await expect(page.getByText("In use").first()).toBeVisible();
  await expect(page.getByText(/Downloading/)).toHaveCount(0);
});

test("Setup: the banner opens a checklist built from the real state", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: "Open setup" }).click();
  await expect(page.getByText("Set up ChurchTranslate")).toBeVisible();
  for (const t of [
    "Sound input",
    "AI models on this computer",
    "Russian translation",
    "Russian voice",
    "Listening over the internet",
  ])
    await expect(page.getByText(t, { exact: false }).first()).toBeVisible();
  await expect(page.getByText("Choose the mixer or microphone the sermon comes from.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Finish setup" })).toBeDisabled();
  await page.getByRole("button", { name: "Choose input" }).click();
  await expect(page.getByText("Audio devices").first()).toBeVisible();
});

test("Settings: performance profile changes the automatic models; backup and restore", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Settings/ }).click();
  await page.getByRole("button", { name: "Hardware & performance" }).click();
  const profile = page.getByRole("button", { name: "Performance profile" });
  await profile.click();
  await page.getByRole("radio", { name: /^Lightweight/ }).click();
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.getByText(/Lightweight profile chosen in Settings/)).toBeVisible();
  await profile.click();
  await page.getByRole("radio", { name: /^Automatic/ }).click();
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.getByText(/Lightweight profile chosen in Settings/)).toHaveCount(0);

  await page.getByRole("button", { name: "Backup & restore" }).click();
  // restore is refused while a session is live (an earlier test leaves one running)
  await page.request.post("/api/session/stop", { headers: { "x-operator-token": TOKEN } });
  await page.getByRole("button", { name: "Back up now" }).click();
  await expect(page.getByText("Backup saved.")).toBeVisible();
  await expect(page.getByText("Saved by hand").first()).toBeVisible();
  page.once("dialog", (d) => d.accept());
  await page.getByRole("button", { name: "Restore", exact: true }).first().click();
  await expect(page.getByText(/Restored the settings from/)).toBeVisible();
  await expect(page.getByText("Before a restore").first()).toBeVisible();
});

test("Settings: Languages lists English in and Russian out with what is installed", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Settings/ }).click();
  await page.getByRole("button", { name: "Installed languages", exact: true }).click();
  await expect(page.getByText("Русский (ru)")).toBeVisible();
  await expect(page.getByText("English (en)")).toBeVisible();
  await expect(page.getByText(/Bible: Синодальный перевод \(Public domain\) · installed/)).toBeVisible();
  await expect(page.getByRole("switch")).toHaveCount(0);
});

test("Settings: AI Accounts shows honest labels and the manual review never applies without a preview", async ({
  page,
}) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Settings/ }).click();
  await page.getByRole("button", { name: "Paid AI & accounts", exact: true }).click();
  await expect(page.getByText("Local default")).toBeVisible();
  await expect(page.getByText("Manual review only")).toBeVisible();
  await expect(page.getByRole("button", { name: "Download review pack" })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Apply/ })).toBeDisabled();
  await page.getByLabel("Reviewer reply").fill("none");
  await page.getByRole("button", { name: "Preview" }).click();
  await expect(page.getByText(/No corrections found in the reply|has no translations/)).toBeVisible();
  await expect(page.getByRole("button", { name: /^Apply/ })).toBeDisabled();
});

test("Settings: Plugins checks add-ons, never runs code, and imports a glossary pack", async ({ page }) => {
  const H = { "x-operator-token": TOKEN };
  const { folder } = (await (await page.request.get("/api/plugins", { headers: H })).json()) as {
    folder: string;
  };
  const put = (id: string, kind: string, files: Record<string, string>, permissions: string[]) => {
    mkdirSync(join(folder, id), { recursive: true });
    const hashes: Record<string, string> = {};
    for (const [n, body] of Object.entries(files)) {
      writeFileSync(join(folder, id, n), body);
      hashes[n] = createHash("sha256").update(body).digest("hex");
    }
    writeFileSync(
      join(folder, id, "plugin.json"),
      JSON.stringify({ id, name: `Test ${id}`, version: "1.0.0", kind, permissions, files: hashes }),
    );
  };
  put("e2e-terms", "glossary", { "terms.csv": "en,ru\nPotluck dinner,общий ужин\n" }, ["glossary.write"]);
  put("e2e-code", "asr", { "plugin.py": "print('never')\n" }, ["audio.read"]);

  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Settings/ }).click();
  await page.getByRole("button", { name: "Plugins", exact: true }).click();
  await expect(page.getByText("Test e2e-code")).toBeVisible();
  await expect(page.getByText("Code — not run")).toBeVisible();
  await expect(page.getByText(/Code plugins cannot run in this version/)).toBeVisible();
  page.once("dialog", (d) => d.accept());
  await page.getByRole("button", { name: "Import into glossary" }).click();
  await expect(page.getByText("Imported: 1 added, 0 updated.")).toBeVisible();
  await expect(page.getByText("glossary import")).toBeVisible();
});

test("Audio Studio: the Automatic input switch is shown and saved", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Audio Studio/ }).click();
  const sw = page.getByRole("switch", { name: "Automatic input" });
  await expect(sw).toHaveAttribute("aria-checked", "false"); // off only in this test setup
  await sw.click();
  await expect(sw).toHaveAttribute("aria-checked", "true");
  const r = await page.request.get("/api/settings", { headers: { "x-operator-token": TOKEN } });
  expect(
    ((await r.json()) as { settings: { audio_auto: { enabled: boolean } } }).settings.audio_auto.enabled,
  ).toBe(true);
  await sw.click();
  await expect(sw).toHaveAttribute("aria-checked", "false");
});

test("Settings: choose English → Russian or Russian → English; the app follows the choice", async ({
  page,
}) => {
  await page.request.post("/api/session/stop", { headers: { "x-operator-token": TOKEN } });
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Settings/ }).click();
  await expect(page.getByText("Languages & direction").first()).toBeVisible();
  const group = page.getByRole("radiogroup", { name: "Interpretation direction" });
  const enRu = group.getByRole("radio", { name: /^English\s*Русский/ });
  const ruEn = group.getByRole("radio", { name: /^Русский\s*English/ });
  await expect(enRu).toHaveAttribute("aria-checked", "true"); // default unchanged
  await expect(enRu.getByText("Ready")).toBeVisible();
  await expect(ruEn.getByText("Ready")).toBeVisible();
  await expect(ruEn.getByText(/7 of 7 parts built/)).toBeVisible(); // recognition … voice, phones (RE1-RE7)

  await ruEn.click();
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.getByText("Unsaved changes")).toBeHidden();
  await expect(page.getByText("RU → EN")).toBeVisible(); // header badge
  await page.getByRole("button", { name: "Speech recognition", exact: true }).click();
  await expect(page.getByText("Vocabulary hints (Russian)")).toBeVisible();
  await page.getByRole("button", { name: "Translation", exact: true }).click();
  await expect(page.getByText(/apply to both directions/)).toBeVisible();
  await page.getByRole("button", { name: /^Live Studio/ }).click();
  await expect(page.getByRole("heading", { name: "Russian transcript" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "English interpretation" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "English voice" })).toBeVisible(); // RE6
  await page.getByTestId("qr-open").click(); // the phone card opens from the top-bar QR code button
  await expect(page.getByRole("heading", { name: /^Phones/ }).first()).toBeVisible(); // real phone card (RE7)
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: /^Settings/ }).click();
  await page
    .getByRole("navigation", { name: "Settings sections" })
    .getByRole("button", { name: "Voice" })
    .click();
  await page.getByRole("button", { name: "English voice" }).click();
  const english = page.getByRole("radiogroup", { name: "English voice" });
  await expect(english.getByText("Heart (Kokoro)")).toBeVisible();
  await expect(english.getByText("Lessac (Piper)")).toBeVisible();
  await expect(page.getByRole("radiogroup", { name: "Russian voice" })).toHaveCount(0);
  const res = page.waitForResponse((r) => r.url().endsWith("/api/speech/preview"));
  await page.getByRole("button", { name: "Preview Lessac (Piper)" }).click(); // real Piper English voice
  expect((await res).status()).toBe(200);
  await page.getByRole("button", { name: "Languages & direction", exact: true }).click();

  await enRu.click();
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.getByText("EN → RU")).toBeVisible();
  await page.getByRole("button", { name: /^Live Studio/ }).click();
  await expect(page.getByRole("heading", { name: "English transcript" })).toBeVisible();
});

test("Interface language: the operator screens switch to Russian and back; sermon text is never changed", async ({
  page,
}) => {
  const H = { "x-operator-token": TOKEN };
  test.info().annotations.push({ type: "cleanup-ui", description: "interface language reset" });
  expect(
    (
      await page.request.patch("/api/settings", {
        headers: H,
        data: { general: { interface_language: "ru" } },
      })
    ).status(),
  ).toBe(200);
  await page.goto(`/#token=${TOKEN}`);
  await expect(page.locator("html")).toHaveAttribute("lang", "ru");
  await expect(page.getByRole("button", { name: /^Настройки/ })).toBeVisible();
  await expect(page.getByText("Трансляция").first()).toBeVisible();
  const pages: [RegExp, string][] = [
    [/^Звук/, "audio"], [/^Сеансы/, "sessions"], [/^Библия/, "bible"], [/^Глоссарий/, "glossary"],
    [/^Модели/, "models"], [/^Настройки/, "settings"], [/^Мастер настройки/, "setup"], [/^Проверка перевода/, "review"],
    [/^Оборудование/, "hardware"],
  ]; // prettier-ignore
  const left: string[] = []; // English still on screen (names and model ids are expected)
  for (const [name, shot] of pages) {
    await page.getByRole("button", { name }).first().click();
    await page.waitForTimeout(2500);
    await page.screenshot({ path: `test-results/ui-ru-${shot}.png`, fullPage: true });
    left.push(
      ...(await page.evaluate(() => {
        const out: string[] = [];
        const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        for (let n = w.nextNode(); n; n = w.nextNode()) {
          const t = (n.nodeValue ?? "").trim();
          if (/[A-Za-z]{3}/.test(t) && !/[А-Яа-яЁё]/.test(t)) out.push(t);
        }
        return out;
      })),
    );
  }
  await page
    .getByRole("button", { name: /^Трансляция/ })
    .first()
    .click();
  await page.screenshot({ path: "test-results/ui-ru-live.png", fullPage: true });
  const fs = await import("node:fs");
  fs.writeFileSync("test-results/ui-ru-english-left.json", JSON.stringify([...new Set(left)], null, 1));
  // back to English: one click in Settings
  await page
    .getByRole("button", { name: /^Настройки/ })
    .first()
    .click();
  await page.getByText("Общие", { exact: true }).first().click();
  await page.getByLabel("Язык интерфейса").first().selectOption("en");
  await page.getByRole("button", { name: "Сохранить", exact: true }).click();
  await expect(page.locator("html")).not.toHaveAttribute("lang", "ru", { timeout: 15_000 });
  await expect(page.getByRole("button", { name: /^Settings/ })).toBeVisible();
});

test.afterEach(async ({ page }, info) => {
  if (!info.annotations.some((a) => a.type === "cleanup-ui")) return;
  await page.request.patch("/api/settings", {
    headers: { "x-operator-token": TOKEN },
    data: { general: { interface_language: "en" } },
  });
});

test("Settings: long choices open as a click-to-open list (models, voices, profiles)", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Settings/ }).click();
  await page
    .getByRole("navigation", { name: "Settings sections" })
    .getByRole("button", { name: "Translation", exact: true })
    .click();
  const model = page.getByRole("button", { name: "Translation model" });
  const list = page.getByRole("dialog", { name: "Translation model" });
  await expect(list).toHaveCount(0); // closed: only the current choice is shown
  await expect(model).toContainText(/Automatic|\d\. /);
  await model.click();
  await expect(list.getByRole("radio")).not.toHaveCount(0);
  await page.keyboard.press("Escape");
  await expect(list).toHaveCount(0);
  await model.click();
  await page.getByText("Every model runs on this computer").click(); // a click outside closes it
  await expect(list).toHaveCount(0);
  await model.click();
  await list.getByRole("radio", { checked: true }).click(); // choosing (the same model: nothing to save) closes it
  await expect(list).toHaveCount(0);
});

test("Settings: every switch knob stays inside its track, on and off", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Settings/ }).click();
  const nav = page.getByRole("navigation", { name: "Settings sections" });
  let checked = 0;
  for (const section of await nav.getByRole("button").all()) {
    await section.click();
    for (const sw of await page.getByRole("switch").all()) {
      const track = await sw.boundingBox();
      const knob = await sw.locator("span").first().boundingBox();
      if (!track || !knob) continue;
      checked++;
      expect(knob.x).toBeGreaterThanOrEqual(track.x - 0.5);
      expect(knob.x + knob.width).toBeLessThanOrEqual(track.x + track.width + 0.5);
    }
  }
  expect(checked).toBeGreaterThan(5);
});

test("Audio Studio: the mixer setup wizard walks through its 12 steps and closes", async ({ page }) => {
  await page.goto(`/#token=${TOKEN}`);
  await page.getByRole("button", { name: /^Audio Studio/ }).click();
  await page.getByRole("button", { name: "Set up a mixer (step by step)" }).click();
  const wizard = page.getByRole("dialog", { name: "Mixer setup" });
  await expect(wizard.getByText("Step 1 of 12: Detect audio hardware")).toBeVisible();
  await expect(wizard.getByText("Plug the mixer's USB cable")).toBeVisible();
  await wizard.getByRole("button", { name: "Next" }).click();
  await expect(wizard.getByText("Step 2 of 12: Select the mixer")).toBeVisible();
  // without a chosen, running mixer the wizard cannot go further
  await expect(wizard.getByRole("button", { name: "Next" })).toBeDisabled();
  await wizard.getByRole("button", { name: "Back" }).click();
  await expect(wizard.getByText("Step 1 of 12")).toBeVisible();
  await wizard.getByRole("button", { name: "Close" }).click();
  await expect(wizard).toBeHidden();
});
