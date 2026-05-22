export const BOS = "<BOS>";
export const EOS = "<EOS>";

export async function loadDatasetIndex() {
  const response = await fetch("./data/index.json", { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Could not load dataset index (${response.status})`);
  }
  const index = await response.json();
  if (!Array.isArray(index.datasets) || index.datasets.length === 0) {
    throw new Error("Dataset index must contain at least one dataset.");
  }
  return index;
}

export async function loadDatasetPack(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Could not load dataset pack (${response.status})`);
  }
  const pack = await response.json();
  assertDatasetPack(pack);
  return pack;
}

export function assertDatasetPack(pack) {
  const errors = validateDatasetPack(pack);
  if (errors.length > 0) {
    throw new Error(errors.join(" "));
  }
}

export function validateDatasetPack(pack) {
  const errors = [];
  if (!pack || typeof pack !== "object") {
    return ["Dataset pack must be an object."];
  }
  if (!pack.id || typeof pack.id !== "string") errors.push("Dataset pack needs a string id.");
  if (!pack.title || typeof pack.title !== "string") errors.push("Dataset pack needs a string title.");
  if (!Number.isInteger(pack.seed)) errors.push("Dataset pack needs an integer seed.");
  if (!Number.isInteger(pack.sentenceCount) || pack.sentenceCount < 1) errors.push("sentenceCount must be a positive integer.");
  if (!Number.isInteger(pack.maxSentenceTokens) || pack.maxSentenceTokens < 1) errors.push("maxSentenceTokens must be a positive integer.");
  if (!Array.isArray(pack.tokens) || pack.tokens.length < 3) errors.push("tokens must contain at least three tokens.");

  const tokenSet = new Set(pack.tokens || []);
  if (tokenSet.size !== (pack.tokens || []).length) errors.push("tokens must be unique.");
  if (!tokenSet.has(BOS)) errors.push("tokens must include <BOS>.");
  if (!tokenSet.has(EOS)) errors.push("tokens must include <EOS>.");

  if (!Array.isArray(pack.coreSentences) || pack.coreSentences.length === 0) {
    errors.push("coreSentences must contain at least one sentence.");
  }

  if (Array.isArray(pack.coreSentences)) {
    pack.coreSentences.forEach((sentence, sentenceIndex) => {
      if (!Array.isArray(sentence) || sentence.length === 0) {
        errors.push(`Core sentence ${sentenceIndex + 1} needs tokens.`);
        return;
      }
      if (sentence.length > pack.maxSentenceTokens) {
        errors.push(`Core sentence ${sentenceIndex + 1} is longer than maxSentenceTokens.`);
      }
      sentence.forEach((token) => {
        if (!tokenSet.has(token)) errors.push(`Core sentence token "${token}" is not in the vocabulary.`);
      });
    });
    if (pack.coreSentences.length > pack.sentenceCount) {
      errors.push("coreSentences cannot be longer than sentenceCount.");
    }
  }

  if (!pack.generation || typeof pack.generation !== "object") {
    errors.push("generation must be an object.");
  } else {
    if (!Number.isInteger(pack.generation.count) || pack.generation.count < 1) errors.push("generation.count must be a positive integer.");
    if (!Number.isInteger(pack.generation.seed)) errors.push("generation.seed must be an integer.");
    if (!Number.isInteger(pack.generation.maxNewTokens) || pack.generation.maxNewTokens < 1) errors.push("generation.maxNewTokens must be a positive integer.");
    if (!Number.isFinite(pack.generation.temperature) || pack.generation.temperature <= 0) errors.push("generation.temperature must be positive.");
    if (!Number.isInteger(pack.generation.topK) || pack.generation.topK < 1) errors.push("generation.topK must be a positive integer.");
    validateTokenArray(pack.generation.stopTokens || [], tokenSet, errors, "generation.stopTokens");
    if (!Array.isArray(pack.generation.prompts) || pack.generation.prompts.length === 0) {
      errors.push("generation.prompts must contain at least one prompt.");
    } else {
      pack.generation.prompts.forEach((item, promptIndex) => {
        if (!item.label || typeof item.label !== "string") errors.push(`Generation prompt ${promptIndex + 1} needs a label.`);
        validateTokenArray(item.prompt, tokenSet, errors, `Generation prompt ${promptIndex + 1}`);
      });
    }
    validateTransitionRows(pack.generation.transitionRows || [], tokenSet, errors);
    validateTokenArray(pack.generation.movementTokens || [], tokenSet, errors, "generation.movementTokens");
    if (pack.generation.transformerDemoPrompt) {
      validateTokenArray(pack.generation.transformerDemoPrompt.prompt, tokenSet, errors, "generation.transformerDemoPrompt");
    }
    if (pack.generation.transformerCheckpoints && !pack.generation.transformerCheckpoints.every((step) => Number.isInteger(step) && step > 0)) {
      errors.push("generation.transformerCheckpoints must contain positive integers.");
    }
  }

  if (!Array.isArray(pack.evaluationRules) || pack.evaluationRules.length === 0) {
    errors.push("evaluationRules must contain at least one rule.");
  } else {
    pack.evaluationRules.forEach((rule, ruleIndex) => validateEvaluationRule(rule, ruleIndex, tokenSet, errors));
  }

  if (Array.isArray(pack.teachingStatements)) {
    pack.teachingStatements.forEach((statement, statementIndex) => {
      if (!statement.label || typeof statement.label !== "string") errors.push(`Teaching statement ${statementIndex + 1} needs a label.`);
      validateTokenArray(statement.tokens, tokenSet, errors, `Teaching statement ${statementIndex + 1}`);
    });
  }

  return errors;
}

export function generateCorpus(pack) {
  assertDatasetPack(pack);
  return pack.coreSentences.map((sentence) => [...sentence]);
}

export function sentenceWithBoundaries(sentence) {
  return [BOS, ...sentence, EOS];
}

export function createTokenMap(tokens) {
  return new Map(tokens.map((token, index) => [token, index]));
}

function mulberry32(seed) {
  let state = seed >>> 0;
  return function nextRandom() {
    state += 0x6d2b79f5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function validateTokenArray(tokens, tokenSet, errors, label) {
  if (!Array.isArray(tokens) || tokens.length === 0) {
    errors.push(`${label} must be a non-empty token array.`);
    return;
  }
  tokens.forEach((token) => {
    if (!tokenSet.has(token)) errors.push(`${label} token "${token}" is not in the vocabulary.`);
  });
}

function validateTransitionRows(rows, tokenSet, errors) {
  rows.forEach((row, rowIndex) => {
    if (!tokenSet.has(row.from)) errors.push(`Transition row ${rowIndex + 1} from-token is not in the vocabulary.`);
    validateTokenArray(row.to, tokenSet, errors, `Transition row ${rowIndex + 1}`);
  });
}

function validateEvaluationRule(rule, ruleIndex, tokenSet, errors) {
  if (!rule.id || typeof rule.id !== "string") errors.push(`Evaluation rule ${ruleIndex + 1} needs an id.`);
  if (!rule.label || typeof rule.label !== "string") errors.push(`Evaluation rule ${ruleIndex + 1} needs a label.`);
  if (!rule.type || typeof rule.type !== "string") errors.push(`Evaluation rule ${ruleIndex + 1} needs a type.`);
  if (rule.type === "containsToken" && !tokenSet.has(rule.token)) {
    errors.push(`Evaluation rule ${rule.id || ruleIndex + 1} token is not in the vocabulary.`);
  }
  if ((rule.type === "containsAny" || rule.type === "startsWithAny") && !Array.isArray(rule.sequences)) {
    errors.push(`Evaluation rule ${rule.id || ruleIndex + 1} needs sequences.`);
  }
  if (Array.isArray(rule.sequences)) {
    rule.sequences.forEach((sequence, sequenceIndex) => {
      validateTokenArray(sequence, tokenSet, errors, `Evaluation rule ${rule.id || ruleIndex + 1} sequence ${sequenceIndex + 1}`);
    });
  }
}
