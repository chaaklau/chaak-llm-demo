import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { BigramModel } from "../src/bigram.js";
import { generateCorpus, validateDatasetPack } from "../src/data.js";
import { buildCorpusProfile, evaluateGeneratedSentences, generateModelSentences } from "../src/generation.js";
import { DEFAULT_TRANSFORMER_CONFIG, describeTransformerStructure } from "../src/tiny-transformer.js";

const pack = JSON.parse(await readFile(new URL("../data/mini-english-toy.json", import.meta.url), "utf8"));

test("mini English dataset validates and generates the configured corpus", () => {
  assert.deepEqual(validateDatasetPack(pack), []);
  const corpus = generateCorpus(pack);
  assert.equal(corpus.length, 60);
  assert.deepEqual(corpus.slice(0, pack.coreSentences.length), pack.coreSentences);
  const tokenSet = new Set(pack.tokens);
  for (const sentence of corpus) {
    assert.ok(sentence.length <= pack.maxSentenceTokens);
    for (const token of sentence) {
      assert.ok(tokenSet.has(token), `${token} should be in the vocabulary`);
    }
  }
  for (const prompt of pack.generation.prompts) {
    for (const token of prompt.prompt) assert.ok(tokenSet.has(token));
  }
});

test("the generated corpus keeps the intended front-token and Jayden pattern", () => {
  const corpus = generateCorpus(pack);
  const frontTokens = new Set(["Jayden,", "Sis,", "Hey,"]);
  assert.ok(corpus.every((sentence) => frontTokens.has(sentence[0])), "every sentence should begin with a front token");
  assert.ok(
    corpus.filter((sentence) => sentence[0] === "Jayden,").length >= 15
    && corpus.filter((sentence) => sentence[0] === "Jayden,").length <= 20,
    "Jayden, should appear around 18 times in the generated corpus"
  );
  assert.ok(!corpus.some((sentence) => sentence.join(" ") === "Jayden, drink juice !"), "Jayden should not directly drink juice in the corpus");
  assert.ok(!pack.coreSentences.some((sentence) => sentence[0] === "Jayden," && sentence[1] === "let's"));
  assert.ok(!corpus.some((sentence) => sentence[0] === "Jayden," && sentence[1] === "let's"), "Jayden, let's should be a withheld transformer prompt");
  const letsNextWords = new Set(corpus
    .filter((sentence) => sentence.includes("let's"))
    .map((sentence) => sentence[sentence.indexOf("let's") + 1]));
  assert.deepEqual([...letsNextWords].sort(), ["drink", "go", "play", "study"]);

  const directDrinkByFront = new Map();
  for (const sentence of corpus) {
    if (sentence[1] !== "drink") continue;
    const drinks = directDrinkByFront.get(sentence[0]) || new Set();
    drinks.add(sentence[2]);
    directDrinkByFront.set(sentence[0], drinks);
  }

  assert.ok([...directDrinkByFront.get("Jayden,")].every((t) => t === "water" || t === "more"), "Jayden should only drink water (directly or with 'more')");
  assert.ok([...directDrinkByFront.get("Sis,")].every((t) => t === "water" || t === "juice" || t === "more"), "Sis should only drink water or juice (directly or with 'more')");
  assert.ok([...directDrinkByFront.get("Hey,")].every((t) => t === "water" || t === "juice" || t === "more"), "Hey should only drink water or juice (directly or with 'more')");
});

test("bigram predictions are identical for starts with the same final token", () => {
  const corpus = generateCorpus(pack);
  const bigram = new BigramModel(pack.tokens);
  bigram.fit(corpus);
  assert.deepEqual(
    bigram.predict(["<BOS>", "Jayden,", "drink"]),
    bigram.predict(["<BOS>", "Sis,", "drink"])
  );
});

test("bigram generation produces ten evaluable sentences", () => {
  const corpus = generateCorpus(pack);
  const bigram = new BigramModel(pack.tokens);
  bigram.fit(corpus);
  const profile = buildCorpusProfile(pack, corpus);
  const generated = generateModelSentences(bigram, pack, { seedOffset: 11 });
  const evaluated = evaluateGeneratedSentences(generated, pack, profile);

  assert.equal(generated.length, 10);
  assert.equal(evaluated.summary.total, 10);
  assert.ok(evaluated.summary.local > 0);
  assert.ok(evaluated.sentences.every((sentence) => sentence.text.length > 0));
});

test("tiny transformer structure has the expected trainable parameter count", () => {
  const structure = describeTransformerStructure(pack.tokens.length, DEFAULT_TRANSFORMER_CONFIG);
  assert.equal(structure.total, 940);
  assert.deepEqual(
    structure.rows.map((row) => [row.label, row.count]),
    [
      ["Token embeddings", 160],
      ["Position embeddings", 64],
      ["Self-attention Q, K, V, O", 256],
      ["Feed-forward layer", 280],
      ["Output softmax", 180]
    ]
  );
});
