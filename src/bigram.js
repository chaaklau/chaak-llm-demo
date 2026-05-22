import { BOS, EOS, sentenceWithBoundaries } from "./data.js";

export class BigramModel {
  constructor(tokens, options = {}) {
    this.tokens = tokens;
    this.smoothing = options.smoothing ?? 0.25;
    this.tokenToId = new Map(tokens.map((token, index) => [token, index]));
    this.counts = [];
    this.probabilities = [];
    this.reset();
  }

  reset() {
    const size = this.tokens.length;
    this.counts = Array.from({ length: size }, () => Array(size).fill(this.smoothing));
    this.probabilities = Array.from({ length: size }, () => Array(size).fill(1 / size));
  }

  fit(sentences) {
    this.reset();
    for (const sentence of sentences) {
      const sequence = sentenceWithBoundaries(sentence);
      for (let index = 0; index < sequence.length - 1; index += 1) {
        const fromId = this.idFor(sequence[index]);
        const toId = this.idFor(sequence[index + 1]);
        this.counts[fromId][toId] += 1;
      }
    }
    this.normalize();
  }

  normalize() {
    this.probabilities = this.counts.map((row) => {
      const rowTotal = row.reduce((sum, value) => sum + value, 0);
      return row.map((value) => value / rowTotal);
    });
  }

  predict(promptTokens) {
    const previousToken = promptTokens[promptTokens.length - 1] ?? BOS;
    return this.probabilitiesAfter(previousToken);
  }

  probabilitiesAfter(previousToken) {
    const previousId = this.tokenToId.has(previousToken) ? this.idFor(previousToken) : this.idFor(EOS);
    return [...this.probabilities[previousId]];
  }

  transitionRows(rows) {
    return rows.map((row) => {
      const fromId = this.idFor(row.from);
      const probabilities = this.probabilitiesAfter(row.from);
      const observedCounts = this.counts[fromId].map((count) => Math.max(0, count - this.smoothing));
      const observedTotal = observedCounts.reduce((sum, count) => sum + count, 0);
      return {
        from: row.from,
        total: observedTotal,
        options: row.to.map((toToken) => ({
          to: toToken,
          probability: probabilities[this.idFor(toToken)],
          count: observedCounts[this.idFor(toToken)]
        }))
      };
    });
  }

  topPrediction(promptTokens) {
    const probabilities = this.predict(promptTokens);
    let bestIndex = 0;
    for (let index = 1; index < probabilities.length; index += 1) {
      if (probabilities[index] > probabilities[bestIndex]) bestIndex = index;
    }
    return { token: this.tokens[bestIndex], probability: probabilities[bestIndex] };
  }

  idFor(token) {
    if (!this.tokenToId.has(token)) {
      throw new Error(`Unknown token "${token}"`);
    }
    return this.tokenToId.get(token);
  }
}
