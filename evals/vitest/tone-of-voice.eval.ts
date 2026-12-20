import { expect } from "vitest";
import { createJudge, describeEval } from "vitest-evals";
import { createRecipeHarness, recipeCases } from "@introspection-ai/vitest-evals";

// Framing around the post, a heading or a fence: the reply is not the post alone.
const FRAMING = /^(here('s| is)|sure|certainly|i('ll| will) |let me)|```|^#/im;

// The demo author's markers, as training/demo/ writes them.
const MARKERS: Record<string, (text: string) => boolean> = {
  lowercase: (text) => (text.match(/[A-Z]/g) ?? []).length <= 1,
  number_first: (text) => /\d/.test(lines(text)[0] ?? ""),
  ends_rule: (text) => (lines(text).at(-1) ?? "").trim().toLowerCase().startsWith("rule:"),
  short_paragraphs: (text) => {
    const paragraphs = text.trim().split(/\n\s*\n/).filter((part) => part.trim());
    return paragraphs.length > 0 && paragraphs.filter((part) => words(part) <= 40).length >= 0.8 * paragraphs.length;
  },
  length: (text) => words(text) >= 40 && words(text) <= 350,
};

function lines(text: string): string[] {
  return text.split("\n").filter((line) => line.trim());
}

function words(text: string): number {
  return text.split(/\s+/).filter(Boolean).length;
}

const PostOnly = createJudge<unknown, string>("post_only", ({ output }) => ({
  score: output.trim() && !FRAMING.test(output) ? 1 : 0,
  metadata: { rationale: FRAMING.test(output) ? `framed: ${output.slice(0, 120)}` : "the post alone" },
}));

const markerJudge = (name: string) =>
  createJudge<unknown, string>(name, ({ output }) => ({
    score: MARKERS[name](output) ? 1 : 0,
    metadata: { rationale: MARKERS[name](output) ? `has ${name}` : `lacks ${name}` },
  }));

describeEval("Tone-of-voice held-out prompts", { harness: createRecipeHarness(), judgeThreshold: null }, (it) => {
  it.for(recipeCases("tone-of-voice"))("$name", async ({ input }, { run }) => {
    const result = await run(input);
    await expect(result.output).toSatisfyJudge(PostOnly, { threshold: null });
    for (const name of Object.keys(MARKERS)) {
      await expect(result.output).toSatisfyJudge(markerJudge(name), { threshold: null });
    }
  });
});
