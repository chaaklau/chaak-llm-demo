import { BOS, EOS, sentenceWithBoundaries } from "./data.js";

export const DEFAULT_TRANSFORMER_CONFIG = {
  contextLength: 8,
  embeddingSize: 8,
  feedForwardSize: 16,
  learningRate: 0.07,
  seed: 1337
};

export function describeTransformerStructure(vocabSize, options = {}) {
  const config = { ...DEFAULT_TRANSFORMER_CONFIG, ...options };
  const dModel = config.embeddingSize;
  const contextLength = config.contextLength;
  const ffSize = config.feedForwardSize;
  const rows = [
    {
      label: "Token embeddings",
      shape: `${vocabSize} x ${dModel}`,
      count: vocabSize * dModel
    },
    {
      label: "Position embeddings",
      shape: `${contextLength} x ${dModel}`,
      count: contextLength * dModel
    },
    {
      label: "Self-attention Q, K, V, O",
      shape: `4 x ${dModel} x ${dModel}`,
      count: 4 * dModel * dModel
    },
    {
      label: "Feed-forward layer",
      shape: `${dModel} x ${ffSize} + ${ffSize} + ${ffSize} x ${dModel} + ${dModel}`,
      count: dModel * ffSize + ffSize + ffSize * dModel + dModel
    },
    {
      label: "Output softmax",
      shape: `${dModel} x ${vocabSize} + ${vocabSize}`,
      count: dModel * vocabSize + vocabSize
    }
  ];

  return {
    vocabSize,
    contextLength,
    embeddingSize: dModel,
    feedForwardSize: ffSize,
    rows,
    total: rows.reduce((sum, row) => sum + row.count, 0)
  };
}

export function prepareTrainingExamples(sentences, tokenToId, contextLength) {
  const inputs = [];
  const labels = [];
  for (const sentence of sentences) {
    const sequence = sentenceWithBoundaries(sentence);
    for (let index = 1; index < sequence.length; index += 1) {
      const prompt = sequence.slice(0, index);
      inputs.push(encodeContext(prompt, tokenToId, contextLength));
      labels.push(tokenToId.get(sequence[index]));
    }
  }
  return { inputs, labels };
}

export function encodeContext(promptTokens, tokenToId, contextLength) {
  const padId = tokenToId.get(BOS);
  const trimmed = promptTokens.slice(-contextLength);
  const padded = Array(contextLength).fill(padId);
  const offset = contextLength - trimmed.length;
  trimmed.forEach((token, index) => {
    if (!tokenToId.has(token)) {
      throw new Error(`Unknown token "${token}"`);
    }
    padded[offset + index] = tokenToId.get(token);
  });
  return padded;
}

export class TinyTransformer {
  constructor(tokens, options = {}) {
    if (!globalThis.tf) {
      throw new Error("TensorFlow.js is not available.");
    }
    this.tf = globalThis.tf;
    this.tokens = tokens;
    this.tokenToId = new Map(tokens.map((token, index) => [token, index]));
    this.vocabSize = tokens.length;
    this.config = { ...DEFAULT_TRANSFORMER_CONFIG, ...options };
    this.contextLength = this.config.contextLength;
    this.embeddingSize = this.config.embeddingSize;
    this.feedForwardSize = this.config.feedForwardSize;
    this.seedCursor = this.config.seed;
    this.buildVariables();
  }

  buildVariables() {
    const tf = this.tf;
    const dModel = this.embeddingSize;
    const ffSize = this.feedForwardSize;
    const vocabSize = this.vocabSize;
    const contextLength = this.contextLength;
    const init = (shape, scale = 0.08) => tf.variable(tf.randomNormal(shape, 0, scale, "float32", this.nextSeed()));
    const zeros = (shape) => tf.variable(tf.zeros(shape));

    this.tokenEmbedding = init([vocabSize, dModel], 0.08);
    this.positionalEmbedding = init([contextLength, dModel], 0.05);
    this.queryWeights = init([dModel, dModel], 0.12);
    this.keyWeights = init([dModel, dModel], 0.12);
    this.valueWeights = init([dModel, dModel], 0.12);
    this.attentionOutputWeights = init([dModel, dModel], 0.08);
    this.feedForwardIn = init([dModel, ffSize], 0.1);
    this.feedForwardInBias = zeros([ffSize]);
    this.feedForwardOut = init([ffSize, dModel], 0.1);
    this.feedForwardOutBias = zeros([dModel]);
    this.outputWeights = init([dModel, vocabSize], 0.08);
    this.outputBias = zeros([vocabSize]);

    this.trainableVariables = [
      this.tokenEmbedding,
      this.positionalEmbedding,
      this.queryWeights,
      this.keyWeights,
      this.valueWeights,
      this.attentionOutputWeights,
      this.feedForwardIn,
      this.feedForwardInBias,
      this.feedForwardOut,
      this.feedForwardOutBias,
      this.outputWeights,
      this.outputBias
    ];

    this.initialTokenEmbedding = this.tokenEmbedding.clone();
    this.initialPositionalEmbedding = this.positionalEmbedding.clone();
    this.initialQueryWeights = this.queryWeights.clone();
    this.initialKeyWeights = this.keyWeights.clone();
    this.initialValueWeights = this.valueWeights.clone();
    this.initialAttentionOutputWeights = this.attentionOutputWeights.clone();
    this.initialFeedForwardIn = this.feedForwardIn.clone();
    this.initialFeedForwardInBias = this.feedForwardInBias.clone();
    this.initialFeedForwardOut = this.feedForwardOut.clone();
    this.initialFeedForwardOutBias = this.feedForwardOutBias.clone();
    this.initialOutputWeights = this.outputWeights.clone();
    this.initialOutputBias = this.outputBias.clone();
    this.optimizer = tf.train.adam(this.config.learningRate);
    this.causalMask = tf.tidy(() => {
      const visible = tf.linalg.bandPart(tf.ones([contextLength, contextLength]), -1, 0);
      return tf.sub(1, visible).mul(-1e9).expandDims(0);
    });
  }

  nextSeed() {
    this.seedCursor += 1;
    return this.seedCursor;
  }

  trainStep(inputTensor, labelTensor) {
    const tf = this.tf;
    const lossTensor = this.optimizer.minimize(() => {
      const logits = this.forward(inputTensor).logits;
      const labels = tf.oneHot(labelTensor, this.vocabSize);
      return tf.losses.softmaxCrossEntropy(labels, logits).mean();
    }, true, this.trainableVariables);
    const loss = lossTensor.dataSync()[0];
    lossTensor.dispose();
    return loss;
  }

  evaluateLoss(inputTensor, labelTensor) {
    const tf = this.tf;
    const lossTensor = tf.tidy(() => {
      const logits = this.forward(inputTensor).logits;
      const labels = tf.oneHot(labelTensor, this.vocabSize);
      return tf.losses.softmaxCrossEntropy(labels, logits).mean();
    });
    const loss = lossTensor.dataSync()[0];
    lossTensor.dispose();
    return loss;
  }

  evaluateAccuracy(inputTensor, labelTensor) {
    const tf = this.tf;
    const accuracyTensor = tf.tidy(() => {
      const logits = this.forward(inputTensor).logits;
      const predictions = logits.argMax(-1);
      return predictions.equal(labelTensor).mean();
    });
    const accuracy = accuracyTensor.dataSync()[0];
    accuracyTensor.dispose();
    return accuracy;
  }

  predict(promptTokens) {
    const tf = this.tf;
    const probabilitiesTensor = tf.tidy(() => {
      const input = tf.tensor2d([encodeContext(promptTokens, this.tokenToId, this.contextLength)], [1, this.contextLength], "int32");
      const logits = this.forward(input).logits;
      return tf.softmax(logits).squeeze();
    });
    const probabilities = Array.from(probabilitiesTensor.dataSync());
    probabilitiesTensor.dispose();
    return probabilities;
  }

  topPrediction(promptTokens) {
    const probabilities = this.predict(promptTokens);
    let bestIndex = 0;
    for (let index = 1; index < probabilities.length; index += 1) {
      if (probabilities[index] > probabilities[bestIndex]) bestIndex = index;
    }
    return { token: this.tokens[bestIndex], probability: probabilities[bestIndex] };
  }

  attentionForPrompt(promptTokens) {
    const tf = this.tf;
    const contextTokens = promptTokens.slice(-this.contextLength);
    const attentionTensor = tf.tidy(() => {
      const input = tf.tensor2d([encodeContext(promptTokens, this.tokenToId, this.contextLength)], [1, this.contextLength], "int32");
      const attention = this.forward(input).attention;
      return attention.squeeze([0]).slice([this.contextLength - 1, 0], [1, this.contextLength]).squeeze();
    });
    const allWeights = Array.from(attentionTensor.dataSync());
    attentionTensor.dispose();

    const start = this.contextLength - contextTokens.length;
    const visibleWeights = allWeights.slice(start);
    const visibleTotal = visibleWeights.reduce((sum, value) => sum + value, 0) || 1;
    return {
      tokens: contextTokens,
      weights: visibleWeights.map((value) => value / visibleTotal)
    };
  }

  parameterMovements(selectedTokens) {
    return selectedTokens.map((token) => {
      const tokenId = this.tokenToId.get(token);
      return {
        token,
        embedding: this.rowMovement(this.tokenEmbedding, this.initialTokenEmbedding, tokenId),
        output: this.outputMovement(tokenId)
      };
    });
  }

  embeddingDeltaMatrix() {
    const tf = this.tf;
    const deltaTensor = tf.tidy(() => this.tokenEmbedding.sub(this.initialTokenEmbedding));
    const values = deltaTensor.arraySync();
    deltaTensor.dispose();
    return values;
  }

  parameterGroupMovements() {
    const dModel = this.embeddingSize;
    const ffSize = this.feedForwardSize;
    return [
      {
        label: "Token embed.",
        count: this.vocabSize * dModel,
        movement: this.groupMovement([[this.tokenEmbedding, this.initialTokenEmbedding]])
      },
      {
        label: "Position embed.",
        count: this.contextLength * dModel,
        movement: this.groupMovement([[this.positionalEmbedding, this.initialPositionalEmbedding]])
      },
      {
        label: "Attention",
        count: 4 * dModel * dModel,
        movement: this.groupMovement([
          [this.queryWeights, this.initialQueryWeights],
          [this.keyWeights, this.initialKeyWeights],
          [this.valueWeights, this.initialValueWeights],
          [this.attentionOutputWeights, this.initialAttentionOutputWeights]
        ])
      },
      {
        label: "Feed-forward",
        count: dModel * ffSize + ffSize + ffSize * dModel + dModel,
        movement: this.groupMovement([
          [this.feedForwardIn, this.initialFeedForwardIn],
          [this.feedForwardInBias, this.initialFeedForwardInBias],
          [this.feedForwardOut, this.initialFeedForwardOut],
          [this.feedForwardOutBias, this.initialFeedForwardOutBias]
        ])
      },
      {
        label: "Output",
        count: dModel * this.vocabSize + this.vocabSize,
        movement: this.groupMovement([
          [this.outputWeights, this.initialOutputWeights],
          [this.outputBias, this.initialOutputBias]
        ])
      }
    ];
  }

  parameterHeatmapMatrix(columnCount = 8) {
    const groups = [
      { label: "Token emb.", pairs: [[this.tokenEmbedding, this.initialTokenEmbedding]] },
      { label: "Position emb.", pairs: [[this.positionalEmbedding, this.initialPositionalEmbedding]] },
      { label: "Attention Q", pairs: [[this.queryWeights, this.initialQueryWeights]] },
      { label: "Attention K", pairs: [[this.keyWeights, this.initialKeyWeights]] },
      { label: "Attention V", pairs: [[this.valueWeights, this.initialValueWeights]] },
      { label: "Attention O", pairs: [[this.attentionOutputWeights, this.initialAttentionOutputWeights]] },
      { label: "FF in", pairs: [[this.feedForwardIn, this.initialFeedForwardIn], [this.feedForwardInBias, this.initialFeedForwardInBias]] },
      { label: "FF out", pairs: [[this.feedForwardOut, this.initialFeedForwardOut], [this.feedForwardOutBias, this.initialFeedForwardOutBias]] },
      { label: "Output W", pairs: [[this.outputWeights, this.initialOutputWeights]] },
      { label: "Output bias", pairs: [[this.outputBias, this.initialOutputBias]] }
    ];

    return {
      labels: groups.map((group) => group.label),
      matrix: groups.map((group) => this.chunkedDeltaMovement(group.pairs, columnCount))
    };
  }

  rowMovement(current, initial, rowIndex) {
    const tf = this.tf;
    const movementTensor = tf.tidy(() => current.slice([rowIndex, 0], [1, -1]).sub(initial.slice([rowIndex, 0], [1, -1])).norm());
    const movement = movementTensor.dataSync()[0];
    movementTensor.dispose();
    return movement;
  }

  outputMovement(tokenId) {
    const tf = this.tf;
    const movementTensor = tf.tidy(() => {
      const weightMove = this.outputWeights.slice([0, tokenId], [-1, 1]).sub(this.initialOutputWeights.slice([0, tokenId], [-1, 1])).norm();
      const biasMove = this.outputBias.slice([tokenId], [1]).sub(this.initialOutputBias.slice([tokenId], [1])).abs().squeeze();
      return weightMove.add(biasMove);
    });
    const movement = movementTensor.dataSync()[0];
    movementTensor.dispose();
    return movement;
  }

  groupMovement(pairs) {
    const tf = this.tf;
    const movementTensor = tf.tidy(() => {
      const squaredNorms = pairs.map(([current, initial]) => current.sub(initial).square().sum());
      return tf.addN(squaredNorms).sqrt();
    });
    const movement = movementTensor.dataSync()[0];
    movementTensor.dispose();
    return movement;
  }

  chunkedDeltaMovement(pairs, columnCount) {
    const values = [];
    for (const [current, initial] of pairs) {
      const deltaTensor = this.tf.tidy(() => current.sub(initial).flatten());
      values.push(...Array.from(deltaTensor.dataSync()));
      deltaTensor.dispose();
    }

    if (values.length === 0) return Array(columnCount).fill(0);
    const chunkSize = Math.ceil(values.length / columnCount);
    const chunks = [];
    for (let column = 0; column < columnCount; column += 1) {
      const start = column * chunkSize;
      const chunk = values.slice(start, start + chunkSize);
      if (!chunk.length) {
        chunks.push(0);
        continue;
      }
      const mean = chunk.reduce((sum, value) => sum + value, 0) / chunk.length;
      const rms = Math.sqrt(chunk.reduce((sum, value) => sum + value * value, 0) / chunk.length);
      chunks.push((mean < 0 ? -1 : 1) * rms);
    }
    return chunks;
  }

  forward(inputTensor) {
    const tf = this.tf;
    const batchSize = inputTensor.shape[0];
    const contextLength = this.contextLength;
    const dModel = this.embeddingSize;

    const tokenVectors = tf.gather(this.tokenEmbedding, inputTensor);
    const positionVectors = this.positionalEmbedding.expandDims(0);
    const x = tokenVectors.add(positionVectors);
    const flatX = x.reshape([-1, dModel]);

    const q = flatX.matMul(this.queryWeights).reshape([batchSize, contextLength, dModel]);
    const k = flatX.matMul(this.keyWeights).reshape([batchSize, contextLength, dModel]);
    const v = flatX.matMul(this.valueWeights).reshape([batchSize, contextLength, dModel]);
    const scores = tf.matMul(q, k, false, true).div(Math.sqrt(dModel)).add(this.causalMask);
    const attention = tf.softmax(scores, -1);
    const attended = tf.matMul(attention, v).reshape([-1, dModel]).matMul(this.attentionOutputWeights).reshape([batchSize, contextLength, dModel]);
    const attentionResidual = x.add(attended);
    const ff = attentionResidual
      .reshape([-1, dModel])
      .matMul(this.feedForwardIn)
      .add(this.feedForwardInBias)
      .relu()
      .matMul(this.feedForwardOut)
      .add(this.feedForwardOutBias)
      .reshape([batchSize, contextLength, dModel]);
    const hidden = attentionResidual.add(ff);
    const lastHidden = hidden.slice([0, contextLength - 1, 0], [batchSize, 1, dModel]).squeeze([1]);
    const logits = lastHidden.matMul(this.outputWeights).add(this.outputBias);

    return { logits, attention };
  }

  dispose() {
    for (const variable of this.trainableVariables) {
      variable.dispose();
    }
    this.initialTokenEmbedding.dispose();
    this.initialPositionalEmbedding.dispose();
    this.initialQueryWeights.dispose();
    this.initialKeyWeights.dispose();
    this.initialValueWeights.dispose();
    this.initialAttentionOutputWeights.dispose();
    this.initialFeedForwardIn.dispose();
    this.initialFeedForwardInBias.dispose();
    this.initialFeedForwardOut.dispose();
    this.initialFeedForwardOutBias.dispose();
    this.initialOutputWeights.dispose();
    this.initialOutputBias.dispose();
    this.causalMask.dispose();
  }
}

export function isSpecialToken(token) {
  return token === BOS || token === EOS;
}
