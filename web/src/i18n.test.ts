import { expect, test } from "bun:test";
import {
  CHINESE_LYRIC_DISMISS_LABEL,
  CHINESE_LYRIC_EASTER_EGGS,
  CHINESE_LYRIC_EASTER_EGG_PROBABILITY,
  COPY,
  LANGUAGES,
  defaultRecordingPassage,
  detectBrowserLanguage,
  detectSynthesisLanguage,
  resolveLanguage,
  selectRecordingPassage,
} from "./i18n";

test("all ten languages provide UDHR Article 1 passages and localized UI copy", () => {
  expect(LANGUAGES.map((entry) => entry.id)).toEqual([
    "Chinese",
    "English",
    "Japanese",
    "Korean",
    "French",
    "German",
    "Spanish",
    "Italian",
    "Portuguese",
    "Russian",
  ]);
  const bcp47 = new Set(LANGUAGES.map((entry) => entry.bcp47));
  expect(bcp47.size).toBe(LANGUAGES.length);

  for (const entry of LANGUAGES) {
    expect(entry.nativeLabel.length).toBeGreaterThan(0);
    expect(entry.udhrCitation.length).toBeGreaterThan(0);
    expect(entry.udhrText.length).toBeGreaterThan(30);
    expect(entry.udhrText).not.toMatch(
      /清晨打开窗户|On a quiet morning|静かな朝に窓を開けると/,
    );
    const copy = COPY[entry.id];
    expect(copy.stepIndicator(1, 2)).toContain("1");
    expect(copy.recordingStatus("3.2")).toContain("3.2");
    expect(copy.generatedDuration("4.5")).toContain("4.5");
    for (const [key, value] of Object.entries(copy)) {
      if (typeof value === "string") {
        expect(value.trim().length, `${entry.id}.${key}`).toBeGreaterThan(0);
      }
    }
  }

  expect(LANGUAGES.find((entry) => entry.id === "Chinese")?.udhrText).toContain(
    "人人生而自由，在尊严和权利上一律平等",
  );
  expect(
    LANGUAGES.find((entry) => entry.id === "Japanese")?.udhrText,
  ).toContain("すべての人間は、生れながらにして自由であり");
  expect(LANGUAGES.find((entry) => entry.id === "Korean")?.udhrText).toContain(
    "모든 인간은 태어날 때부터 자유로우며",
  );
  expect(LANGUAGES.find((entry) => entry.id === "English")?.udhrText).toContain(
    "All human beings are born free and equal",
  );
});

test("browser language detection maps regional tags and falls back to English", () => {
  expect(detectBrowserLanguage(["zh-CN", "en-US"])).toBe("Chinese");
  expect(detectBrowserLanguage(["ja-JP"])).toBe("Japanese");
  expect(detectBrowserLanguage(["ko_KR"])).toBe("Korean");
  expect(detectBrowserLanguage(["sv-SE", "pt-BR"])).toBe("Portuguese");
  expect(detectBrowserLanguage(["nl-NL", "sv-SE"])).toBe("English");
  expect(resolveLanguage("Russian")).toBe("Russian");
  expect(resolveLanguage("Unknown")).toBe("English");
});

test("detectSynthesisLanguage resolves script languages and falls back to auto on mixed or cross-lingual Latin prompts", () => {
  expect(
    detectSynthesisLanguage("你好很高兴见到你，这是一个测试", "Chinese"),
  ).toBe("Chinese");
  expect(detectSynthesisLanguage("你好，这是 WebGPU 测试", "Chinese")).toBe(
    "Chinese",
  );
  expect(detectSynthesisLanguage("こんにちは、テストです。", "Chinese")).toBe(
    "Japanese",
  );
  expect(detectSynthesisLanguage("안녕하세요, 테스트입니다.", "Chinese")).toBe(
    "Korean",
  );
  expect(detectSynthesisLanguage("Привет, это тест.", "English")).toBe(
    "Russian",
  );
  expect(detectSynthesisLanguage("Hello, this is a test.", "English")).toBe(
    "English",
  );
  expect(detectSynthesisLanguage("Bonjour tout le monde.", "French")).toBe(
    "French",
  );
  expect(detectSynthesisLanguage("Hello, this is a test.", "Chinese")).toBe(
    "auto",
  );
  expect(
    detectSynthesisLanguage(
      "法律让人安心。規則への信頼。규칙에 대한 신뢰.",
      "Chinese",
    ),
  ).toBe("auto");
});

test("Simplified Chinese recording selects lyric easter eggs at 80% probability and keeps other languages on UDHR", () => {
  expect(CHINESE_LYRIC_EASTER_EGG_PROBABILITY).toBe(0.8);
  expect(CHINESE_LYRIC_DISMISS_LABEL).toBe("太尬了，换一个");
  expect(CHINESE_LYRIC_EASTER_EGGS.map((entry) => entry.citation)).toEqual([
    "奶龙",
    "爱如火",
    "谁能给我爱",
    "谁能给我爱",
    "坚强笨女人",
    "橘子酸",
  ]);

  const bucketWidth =
    CHINESE_LYRIC_EASTER_EGG_PROBABILITY / CHINESE_LYRIC_EASTER_EGGS.length;
  for (let i = 0; i < CHINESE_LYRIC_EASTER_EGGS.length; i++) {
    const sample = (i + 0.5) * bucketWidth;
    const picked = selectRecordingPassage("Chinese", () => sample);
    const expected = CHINESE_LYRIC_EASTER_EGGS[i]!;
    expect(picked.easterEgg).toBe(true);
    expect(picked.citation).toBe(expected.citation);
    expect(picked.text).toBe(expected.text);
    expect(picked.transcript).not.toContain("\n");
    expect(picked.transcript).toBe(`${expected.text.replaceAll("\n", "，")}。`);
  }

  const fallbackAtBoundary = selectRecordingPassage("Chinese", () => 0.8);
  expect(fallbackAtBoundary).toEqual(defaultRecordingPassage("Chinese"));
  expect(fallbackAtBoundary.easterEgg).toBe(false);
  expect(fallbackAtBoundary.citation).toBe("世界人权宣言 · 第一条");

  const fallbackHigh = selectRecordingPassage("Chinese", () => 0.99);
  expect(fallbackHigh).toEqual(defaultRecordingPassage("Chinese"));

  for (const entry of LANGUAGES) {
    if (entry.id === "Chinese") continue;
    const passage = selectRecordingPassage(entry.id, () => 0);
    expect(passage.easterEgg, entry.id).toBe(false);
    expect(passage.citation, entry.id).toBe(entry.udhrCitation);
    expect(passage.text, entry.id).toBe(entry.udhrText);
    expect(passage.transcript, entry.id).toBe(entry.udhrText);
  }
});
