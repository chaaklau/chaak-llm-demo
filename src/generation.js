import { BOS, EOS, sentenceWithBoundaries } from "./data.js";

export function generateModelSentences(model, pack, options = {}) {
  const config = pack.generation;
  const rng = seededRandom((config.seed + (options.seedOffset ?? 0)) >>> 0);
  const count = options.count ?? config.count ?? 10;
  const prompts = options.prompts ?? config.prompts;
  const sentences = [];

  for (let index = 0; index < count; index += 1) {
    const promptInfo = prompts[index % prompts.length];
    const working = [...promptInfo.prompt];
    const visibleTokens = working.filter((token) => token !== BOS && token !== EOS);

    for (let step = 0; step < config.maxNewTokens; step += 1) {
      const probabilities = model.predict(working);
      const nextToken = sampleToken(pack.tokens, probabilities, rng, {
        temperature: options.temperature ?? config.temperature,
        topK: options.topK ?? config.topK,
        allowEos: visibleTokens.length > 0
      });
      if (nextToken === EOS) break;
      working.push(nextToken);
      if (nextToken !== BOS) visibleTokens.push(nextToken);
      if ((config.stopTokens || []).includes(nextToken)) break;
      if (visibleTokens.length >= (options.maxSentenceTokens ?? pack.maxSentenceTokens)) break;
    }

    sentences.push({
      index: index + 1,
      promptLabel: promptInfo.label,
      prompt: promptInfo.prompt,
      tokens: visibleTokens
    });
  }

  return sentences;
}

export function buildCorpusProfile(pack, corpus) {
  const corpusKeys = new Set(corpus.map((sentence) => keyFor(sentence)));
  const templateKeys = corpusKeys;
  const bigramKeys = new Set();
  for (const sentence of corpus) {
    const sequence = sentenceWithBoundaries(sentence);
    for (let index = 0; index < sequence.length - 1; index += 1) {
      bigramKeys.add(`${sequence[index]}\u0000${sequence[index + 1]}`);
    }
  }
  return { corpusKeys, templateKeys, bigramKeys };
}

export function evaluateGeneratedSentences(sentences, pack, profile) {
  const evaluated = sentences.map((sentence) => evaluateGeneratedSentence(sentence, pack, profile));
  return {
    sentences: evaluated,
    summary: summariseEvaluations(evaluated)
  };
}

export function evaluateGeneratedSentence(sentence, pack, profile) {
  const tokens = stripSpecial(sentence.tokens);
  const matches = [];
  const signals = [];

  for (const rule of pack.evaluationRules) {
    const matched = evaluateRule(rule, tokens, profile);
    if (matched) {
      matches.push(rule);
      if (rule.signal) signals.push(rule);
    }
  }

  return {
    ...sentence,
    tokens,
    text: tokens.join(" "),
    seenInCorpus: profile.corpusKeys.has(keyFor(tokens)),
    knownPattern: profile.templateKeys.has(keyFor(tokens)),
    localGrammar: hasOnlySeenBigrams(tokens, profile),
    matches,
    signals
  };
}

export function summariseEvaluations(evaluations) {
  const total = evaluations.length || 1;
  const known = evaluations.filter((item) => item.seenInCorpus).length;
  const local = evaluations.filter((item) => item.localGrammar).length;
  const negative = evaluations.filter((item) => item.matches.some((rule) => rule.id === "negative")).length;
  const signal = evaluations.filter((item) => item.signals.length > 0).length;
  return {
    total,
    known,
    local,
    negative,
    signal,
    knownRate: known / total,
    localRate: local / total,
    negativeRate: negative / total,
    signalRate: signal / total
  };
}

function evaluateRule(rule, tokens, profile) {
  if (rule.type === "corpusMatch") return profile.corpusKeys.has(keyFor(tokens));
  if (rule.type === "templateMatch") return profile.templateKeys.has(keyFor(tokens));
  if (rule.type === "allBigramsSeen") return hasOnlySeenBigrams(tokens, profile);
  if (rule.type === "containsToken") return tokens.includes(rule.token);
  if (rule.type === "containsAny") return rule.sequences.some((sequence) => containsSequence(tokens, sequence));
  if (rule.type === "startsWithAny") return rule.sequences.some((sequence) => startsWithSequence(tokens, sequence));
  return false;
}

function hasOnlySeenBigrams(tokens, profile) {
  const sequence = sentenceWithBoundaries(tokens);
  for (let index = 0; index < sequence.length - 1; index += 1) {
    if (!profile.bigramKeys.has(`${sequence[index]}\u0000${sequence[index + 1]}`)) return false;
  }
  return true;
}

function containsSequence(tokens, sequence) {
  if (sequence.length > tokens.length) return false;
  for (let start = 0; start <= tokens.length - sequence.length; start += 1) {
    if (sequence.every((token, offset) => tokens[start + offset] === token)) return true;
  }
  return false;
}

function startsWithSequence(tokens, sequence) {
  if (sequence.length > tokens.length) return false;
  return sequence.every((token, index) => tokens[index] === token);
}

function sampleToken(tokens, probabilities, rng, options) {
  const temperature = options.temperature ?? 1;
  const topK = options.topK ?? tokens.length;
  const candidates = probabilities
    .map((probability, index) => ({ token: tokens[index], probability: Math.max(0, probability) }))
    .filter((candidate) => candidate.token !== BOS)
    .filter((candidate) => options.allowEos || candidate.token !== EOS)
    .sort((a, b) => b.probability - a.probability)
    .slice(0, topK);

  const adjusted = candidates.map((candidate) => ({
    token: candidate.token,
    weight: Math.pow(candidate.probability, 1 / temperature)
  }));
  const total = adjusted.reduce((sum, item) => sum + item.weight, 0);
  if (!Number.isFinite(total) || total <= 0) return candidates[0]?.token ?? EOS;

  let draw = rng() * total;
  for (const item of adjusted) {
    draw -= item.weight;
    if (draw <= 0) return item.token;
  }
  return adjusted[adjusted.length - 1].token;
}

function stripSpecial(tokens) {
  return tokens.filter((token) => token !== BOS && token !== EOS);
}

function keyFor(tokens) {
  return stripSpecial(tokens).join("\u0001");
}

function seededRandom(seed) {
  let state = seed >>> 0;
  return function nextRandom() {
    state += 0x6d2b79f5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}
