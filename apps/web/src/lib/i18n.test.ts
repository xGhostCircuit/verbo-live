import { describe, expect, it } from "vitest";
import { translateText } from "./i18n";

describe("Russian operator interface (RE10)", () => {
  it("translates exact interface phrases and keeps their spaces", () => {
    expect(translateText("Settings")).toBe("Настройки");
    expect(translateText(" Live Studio ")).toBe(" Трансляция ");
  });
  it("fills numbers into phrases with numbers", () => {
    expect(translateText("Version 1 · 53 terms · used by the translator and the meaning reviewer")).toBe(
      "Версия 1 · терминов: 53 · используется переводчиком и проверкой смысла",
    );
  });
  it("never touches sermon text, names or Russian", () => {
    expect(translateText("God so loved the world that He gave His only Son.")).toBeNull();
    expect(translateText("MacBook Pro Microphone")).toBeNull();
    expect(translateText("Бог есть любовь.")).toBeNull();
  });
  it("translates the paid AI screens, with their numbers", () => {
    expect(translateText("Paid AI & accounts")).toBe("Платный ИИ и аккаунты");
    expect(translateText("This service: $0.17 · this month $0.55 of $2.00")).toBe(
      "Это служение: $0.17 · в этом месяце $0.55 из $2.00",
    );
    expect(translateText("Saved · ends with …WXYZ")).toBe("Сохранён · оканчивается на …WXYZ");
  });
});
