import { createTokenMap, generateCorpus, loadDatasetIndex, loadDatasetPack } from "./data.js?v=20260522o";
import { BigramModel } from "./bigram.js?v=20260522o";
import { DEFAULT_TRANSFORMER_CONFIG, TinyTransformer, describeTransformerStructure, prepareTrainingExamples } from "./tiny-transformer.js?v=20260522o";
import { buildCorpusProfile, evaluateGeneratedSentences, generateModelSentences } from "./generation.js?v=20260522o";
import {
  drawAttentionHeatmap,
  drawMessage,
  drawNgramTree,
  drawParameterBlockHeatmap,
  drawProbabilityBars,
  drawTrainingChart
} from "./charts.js?v=20260522o";

const TARGET_STEPS = 20;
const HISTORY_EVERY = 1;
const STEP_BURST = 5;

const refs = {
  runtimeStatus: document.querySelector("#runtimeStatus"),
  datasetSelect: document.querySelector("#datasetSelect"),
  promptSelect: document.querySelector("#promptSelect"),
  resetBtn: document.querySelector("#resetBtn"),
  stepBtn: document.querySelector("#stepBtn"),
  burstBtn: document.querySelector("#burstBtn"),
  datasetDescription: document.querySelector("#datasetDescription"),
  sentenceCount: document.querySelector("#sentenceCount"),
  vocabChips: document.querySelector("#vocabChips"),
  corpusList: document.querySelector("#corpusList"),
  toyCorpusStats: document.querySelector("#toyCorpusStats"),
  toyFirstTokens: document.querySelector("#toyFirstTokens"),
  toySentencePreview: document.querySelector("#toySentencePreview"),
  letsSentenceList: document.querySelector("#letsSentenceList"),
  bigramChart: document.querySelector("#bigramChart"),
  transformerChart: document.querySelector("#transformerChart"),
  trainingChart: document.querySelector("#trainingChart"),
  attentionChart: document.querySelector("#attentionChart"),
  transitionChart: document.querySelector("#transitionChart"),
  movementChart: document.querySelector("#movementChart"),
  bigramEvidence: document.querySelector("#bigramEvidence"),
  checkpointPrompt: document.querySelector("#checkpointPrompt"),
  checkpointCorpusStatus: document.querySelector("#checkpointCorpusStatus"),
  checkpointStatus: document.querySelector("#checkpointStatus"),
  checkpointTrainBtn: document.querySelector("#checkpointTrainBtn"),
  checkpointGrid: document.querySelector("#checkpointGrid"),
  statementList: document.querySelector("#statementList"),
  occlusionTarget: document.querySelector("#occlusionTarget"),
  occlusionList: document.querySelector("#occlusionList"),
  parameterCount: document.querySelector("#parameterCount"),
  modelFacts: document.querySelector("#modelFacts"),
  parameterTable: document.querySelector("#parameterTable"),
  generationNote: document.querySelector("#generationNote"),
  bigramGeneratedSummary: document.querySelector("#bigramGeneratedSummary"),
  transformerGeneratedSummary: document.querySelector("#transformerGeneratedSummary"),
  bigramGeneratedList: document.querySelector("#bigramGeneratedList"),
  transformerGeneratedList: document.querySelector("#transformerGeneratedList"),
  bigramTop: document.querySelector("#bigramTop"),
  transformerTop: document.querySelector("#transformerTop"),
  bigramNote: document.querySelector("#bigramNote"),
  transformerNote: document.querySelector("#transformerNote"),
  stepMetric: document.querySelector("#stepMetric"),
  lossMetric: document.querySelector("#lossMetric"),
  fitMetric: document.querySelector("#fitMetric"),
  slides: Array.from(document.querySelectorAll(".slide")),
  prevSlideBtn: document.querySelector("#prevSlideBtn"),
  nextSlideBtn: document.querySelector("#nextSlideBtn"),
  slideCounter: document.querySelector("#slideCounter"),
  indexToggle: document.querySelector("#indexToggle"),
  indexClose: document.querySelector("#indexClose"),
  slideIndex: document.querySelector("#slideIndex"),
  slideIndexList: document.querySelector("#slideIndexList"),
  slideSectionLabel: document.querySelector("#slideSectionLabel"),
  glossaryPopup: document.querySelector("#glossaryPopup"),
  glossaryTerms: Array.from(document.querySelectorAll(".glossary-term"))
};

const state = {
  tfAvailable: Boolean(globalThis.tf),
  datasetIndex: null,
  pack: null,
  corpus: [],
  corpusProfile: null,
  tokenToId: null,
  bigram: null,
  transformer: null,
  trainInputs: null,
  trainLabels: null,
  selectedPromptIndex: 0,
  selectedTransitions: [],
  movementTokens: [],
  step: 0,
  lastLoss: null,
  generatedFit: null,
  bigramGeneration: null,
  transformerGeneration: null,
  transformerCheckpointResults: new Map(),
  history: [],
  currentSlide: 0,
  revealCounts: [],
  glossaryPinned: false,
  activeGlossaryTerm: null
};

wireEvents();
boot();

async function boot() {
  try {
    state.datasetIndex = await loadDatasetIndex();
    populateDatasetSelector();
    if (state.tfAvailable) {
      await globalThis.tf.ready();
      setStatus(`TensorFlow.js ${globalThis.tf.version.tfjs} (${globalThis.tf.getBackend()})`);
    } else {
      setStatus("TensorFlow.js unavailable; bigram view active");
    }
    await loadSelectedDataset();
  } catch (error) {
    setStatus("Setup failed");
    renderFatalError(error);
  }
}

function wireEvents() {
  populateSlideIndex();
  wireGlossary();
  refs.datasetSelect.addEventListener("change", () => {
    loadSelectedDataset();
  });
  refs.promptSelect.addEventListener("change", () => {
    state.selectedPromptIndex = refs.promptSelect.selectedIndex;
    renderAll();
  });
  refs.resetBtn.addEventListener("click", () => {
    resetModels();
  });
  refs.stepBtn.addEventListener("click", async () => {
    await runTrainingAction(1);
  });
  refs.burstBtn.addEventListener("click", async () => {
    await runTrainingAction(STEP_BURST);
  });
  refs.checkpointTrainBtn.addEventListener("click", async () => {
    await trainToNextCheckpoint();
  });
  refs.indexToggle.addEventListener("click", () => {
    setIndexOpen(refs.slideIndex.hidden);
  });
  refs.indexClose.addEventListener("click", () => setIndexOpen(false));
  refs.prevSlideBtn.addEventListener("click", () => advancePresentation(-1));
  refs.nextSlideBtn.addEventListener("click", () => advancePresentation(1));
  window.addEventListener("keydown", (event) => {
    if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return;
    if (event.key === "ArrowLeft") advancePresentation(-1);
    if (event.key === "ArrowRight" || event.key === " ") {
      event.preventDefault();
      advancePresentation(1);
    }
    if (event.key === "Escape") {
      setIndexOpen(false);
      hideGlossary();
    }
  });
  window.addEventListener("resize", () => {
    hideGlossary();
    renderCharts();
  });
  setSlide(0);
}

function populateDatasetSelector() {
  refs.datasetSelect.innerHTML = "";
  for (const dataset of state.datasetIndex.datasets) {
    const option = document.createElement("option");
    option.value = dataset.path;
    option.textContent = dataset.title;
    refs.datasetSelect.append(option);
  }
}

async function loadSelectedDataset() {
  disposeTrainingState();
  const selectedPath = refs.datasetSelect.value || state.datasetIndex.datasets[0].path;
  state.pack = await loadDatasetPack(selectedPath);
  state.corpus = generateCorpus(state.pack);
  state.corpusProfile = buildCorpusProfile(state.pack, state.corpus);
  state.tokenToId = createTokenMap(state.pack.tokens);
  state.bigram = new BigramModel(state.pack.tokens);
  state.bigram.fit(state.corpus);
  state.bigramGeneration = buildGeneratedSample(state.bigram, 11);
  state.selectedPromptIndex = 0;
  state.selectedTransitions = deriveTransitionRows(state.pack);
  state.movementTokens = deriveMovementTokens(state.pack);
  populatePromptSelector();
  selectDefaultPrompt();
  initialiseTransformer();
  renderAll();
}

function initialiseTransformer() {
  state.step = 0;
  state.history = [];
  state.lastLoss = null;
  state.generatedFit = null;
  state.transformerGeneration = null;
  state.transformerCheckpointResults = new Map();

  if (!state.tfAvailable) {
    refs.stepBtn.disabled = true;
    refs.burstBtn.disabled = true;
    return;
  }

  refs.stepBtn.disabled = false;
  refs.burstBtn.disabled = false;
  state.transformer = new TinyTransformer(state.pack.tokens, DEFAULT_TRANSFORMER_CONFIG);
  const examples = prepareTrainingExamples(state.corpus, state.tokenToId, DEFAULT_TRANSFORMER_CONFIG.contextLength);
  state.trainInputs = globalThis.tf.tensor2d(
    examples.inputs,
    [examples.inputs.length, DEFAULT_TRANSFORMER_CONFIG.contextLength],
    "int32"
  );
  state.trainLabels = globalThis.tf.tensor1d(examples.labels, "int32");
  collectMetrics(state.transformer.evaluateLoss(state.trainInputs, state.trainLabels), true);
}

function populatePromptSelector() {
  refs.promptSelect.innerHTML = "";
  for (const promptInfo of state.pack.generation.prompts) {
    const option = document.createElement("option");
    option.textContent = `${promptInfo.label}: ${promptInfo.prompt.join(" ")}`;
    refs.promptSelect.append(option);
  }
}

function selectDefaultPrompt() {
  const index = state.pack.generation.prompts.findIndex((item) => (
    item.prompt.includes("Jayden,") && item.prompt.includes("let's")
  ));
  state.selectedPromptIndex = index >= 0 ? index : 0;
  refs.promptSelect.selectedIndex = state.selectedPromptIndex;
}

function resetModels() {
  disposeTransformerOnly();
  state.bigram = new BigramModel(state.pack.tokens);
  state.bigram.fit(state.corpus);
  initialiseTransformer();
  renderAll();
}

async function runTrainingAction(stepCount) {
  if (!state.tfAvailable || !state.transformer) return;
  setTrainingButtonsDisabled(true);
  try {
    await trainSteps(stepCount);
    renderAll();
  } finally {
    setTrainingButtonsDisabled(false);
    renderTransformerCheckpoints();
  }
}

async function trainToNextCheckpoint() {
  const next = nextCheckpoint();
  if (next == null) return;
  await runTrainingAction(next - state.step);
}

async function trainSteps(count) {
  if (!state.tfAvailable || !state.transformer || !state.trainInputs || !state.trainLabels) return;
  for (let index = 0; index < count; index += 1) {
    const loss = state.transformer.trainStep(state.trainInputs, state.trainLabels);
    state.step += 1;
    state.lastLoss = loss;
    if (state.step % HISTORY_EVERY === 0 || state.step === 1) {
      collectMetrics(loss, true);
    }
    if (checkpointSteps().includes(state.step)) {
      captureTransformerCheckpoint(state.step);
    }
    if ((index + 1) % HISTORY_EVERY === 0) {
      await globalThis.tf.nextFrame();
    }
  }
  collectMetrics(state.lastLoss, false);
}

function collectMetrics(loss, appendHistory) {
  if (!state.transformer) return;
  state.transformerGeneration = buildGeneratedSample(state.transformer, 37);
  state.lastLoss = loss;
  state.generatedFit = state.transformer.evaluateAccuracy(state.trainInputs, state.trainLabels);
  if (appendHistory) {
    state.history.push({ step: state.step, loss, fit: state.generatedFit });
    if (state.history.length > 220) state.history.shift();
  }
}

function renderAll() {
  renderCorpus();
  renderToyLanguage();
  renderNgramLookupSentences();
  renderTeachingStatements();
  renderModelStructure();
  renderGeneratedSamples();
  renderTransformerCheckpoints();
  renderMetrics();
  renderOcclusion();
  renderCharts();
  updateRevealState();
}

function renderCorpus() {
  refs.datasetDescription.textContent = state.pack.description;
  refs.sentenceCount.textContent = `${state.corpus.length} sentences`;
  refs.vocabChips.innerHTML = state.pack.tokens.map((token) => `<span class="chip">${escapeHtml(token)}</span>`).join("");
  refs.corpusList.innerHTML = state.corpus.map((sentence) => `<li>${escapeHtml(sentence.join(" "))}</li>`).join("");
}

function renderToyLanguage() {
  if (!refs.toyCorpusStats || !refs.toyFirstTokens || !refs.toySentencePreview) return;
  refs.toyCorpusStats.textContent = `${state.corpus.length} sentences · ${state.pack.tokens.length} tokens`;

  const frontCounts = new Map();
  for (const sentence of state.corpus) {
    frontCounts.set(sentence[0], (frontCounts.get(sentence[0]) || 0) + 1);
  }
  const frontTokens = ["Jayden,", "Sis,", "Hey,"].filter((token) => frontCounts.has(token));
  refs.toyFirstTokens.innerHTML = frontTokens.map((token) => `
    <div>
      <strong>${escapeHtml(token)}</strong>
      <span>${frontCounts.get(token)} sentences</span>
    </div>
  `).join("");

  const uniqueSentences = [];
  const seen = new Set();
  const sentencePool = [
    ...(state.pack.coreSentences || [])
  ];
  for (const sentence of sentencePool) {
    const key = sentence.join("\u0001");
    if (seen.has(key)) continue;
    seen.add(key);
    uniqueSentences.push(sentence);
    if (uniqueSentences.length >= 10) break;
  }
  refs.toySentencePreview.innerHTML = uniqueSentences
    .map((sentence) => `<li>${escapeHtml(sentence.join(" "))}</li>`)
    .join("");
}

function renderNgramLookupSentences() {
  if (!refs.letsSentenceList) return;
  const lookupToken = "let's";
  const sentencePool = [
    ...(state.pack.coreSentences || [])
  ];
  const seen = new Set();
  const sentences = sentencePool.filter((sentence) => {
    const key = sentence.join("\u0001");
    if (!sentence.includes(lookupToken) || seen.has(key)) return false;
    seen.add(key);
    return true;
  });

  refs.letsSentenceList.innerHTML = sentences.map((sentence) => {
    const lookupIndex = sentence.indexOf(lookupToken);
    const nextIndex = lookupIndex + 1;
    const rendered = sentence.map((token, index) => {
      const classes = [
        index === lookupIndex ? "lookup-token" : "",
        index === nextIndex ? "next-token" : ""
      ].filter(Boolean).join(" ");
      return classes
        ? `<span class="${classes}">${escapeHtml(token)}</span>`
        : `<span>${escapeHtml(token)}</span>`;
    }).join(" ");
    return `<li>${rendered}</li>`;
  }).join("");
}

function renderTeachingStatements() {
  if (!Array.isArray(state.pack.teachingStatements)) {
    refs.statementList.innerHTML = "";
    return;
  }
  const corpusKeys = new Set(state.corpus.map((sentence) => sentence.join("\u0001")));
  refs.statementList.innerHTML = state.pack.teachingStatements.map((statement) => {
    const key = statement.tokens.join("\u0001");
    const isSeen = corpusKeys.has(key);
    const statusText = isSeen ? "In the training corpus" : "Not in the training corpus";
    return `
      <li class="reveal" data-status="${escapeHtml(statement.status)}">
        <strong>${escapeHtml(statement.label)} · ${statusText}</strong>
        <code>${escapeHtml(statement.tokens.join(" "))}</code>
        <span>${escapeHtml(statement.note)}</span>
      </li>
    `;
  }).join("");
}

function renderModelStructure() {
  const structure = describeTransformerStructure(state.pack.tokens.length, DEFAULT_TRANSFORMER_CONFIG);
  refs.parameterCount.textContent = `${structure.total.toLocaleString()} parameters`;
  refs.modelFacts.innerHTML = [
    ["Vocabulary", structure.vocabSize],
    ["Context", structure.contextLength],
    ["Embedding size", structure.embeddingSize],
    ["Feed-forward size", structure.feedForwardSize]
  ].map(([label, value]) => `
    <div>
      <dt>${escapeHtml(label)}</dt>
      <dd>${escapeHtml(value)}</dd>
    </div>
  `).join("");
  refs.parameterTable.innerHTML = structure.rows.map((row) => `
    <tr>
      <td>${escapeHtml(row.label)}</td>
      <td>${escapeHtml(row.shape)}</td>
      <td>${row.count.toLocaleString()}</td>
    </tr>
  `).join("");
}

function renderMetrics() {
  const promptInfo = selectedGenerationPrompt();
  const bigramTop = state.bigram.topPrediction(promptInfo.prompt);
  refs.bigramTop.textContent = `${bigramTop.token} ${formatPercent(bigramTop.probability)}`;
  refs.bigramNote.textContent = `Lookup key: ${promptInfo.prompt[promptInfo.prompt.length - 1]}.`;

  refs.stepMetric.textContent = `Step ${state.step}`;
  refs.lossMetric.textContent = state.lastLoss == null ? "Loss -" : `Loss ${state.lastLoss.toFixed(3)}`;
  refs.fitMetric.textContent = state.generatedFit == null ? "Fit -" : `Fit ${formatPercent(state.generatedFit)}`;

  if (state.transformer) {
    const transformerTop = state.transformer.topPrediction(promptInfo.prompt);
    refs.transformerTop.textContent = `${transformerTop.token} ${formatPercent(transformerTop.probability)}`;
    refs.transformerNote.textContent = state.step < TARGET_STEPS
      ? "Small steps; watch the pattern."
      : "Teaching stop reached.";
  } else {
    refs.transformerTop.textContent = "-";
    refs.transformerNote.textContent = "TensorFlow.js did not load, so the neural model is disabled.";
  }
}

function renderTransformerCheckpoints() {
  if (!refs.checkpointGrid) return;
  const demo = transformerDemoConfig();
  const visiblePrompt = demo.prompt.filter((token) => token !== "<BOS>" && token !== "<EOS>");
  const withheldCount = state.corpus.filter((sentence) => startsWithTokens(sentence, visiblePrompt)).length;
  refs.checkpointPrompt.textContent = visiblePrompt.join(" ");
  refs.checkpointCorpusStatus.textContent = `Corpus starts: ${withheldCount}`;
  refs.checkpointStatus.textContent = state.lastLoss == null
    ? `Step ${state.step}`
    : `Step ${state.step} · loss ${state.lastLoss.toFixed(3)} · fit ${formatPercent(state.generatedFit ?? 0)}`;

  const next = nextCheckpoint();
  refs.checkpointTrainBtn.disabled = !state.tfAvailable || !state.transformer || next == null;
  refs.checkpointTrainBtn.textContent = next == null ? "Checkpoints complete" : `Train to step ${next}`;

  refs.checkpointGrid.innerHTML = checkpointSteps().map((step) => {
    const result = state.transformerCheckpointResults.get(step);
    if (!result) {
      return `
        <section class="checkpoint-card is-empty">
          <div class="checkpoint-heading">
            <strong>Step ${step}</strong>
            <span>waiting</span>
          </div>
          <p>Waiting.</p>
        </section>
      `;
    }

    return `
      <section class="checkpoint-card">
        <div class="checkpoint-heading">
          <strong>Step ${step}</strong>
          <span>${checkpointSummary(result.sentences)}</span>
        </div>
        <ol class="checkpoint-list">
          ${result.sentences.map((sentence) => {
            const quality = checkpointSentenceQuality(sentence);
            return `
            <li data-quality="${escapeHtml(quality.kind)}">
              <span>${escapeHtml(sentence.text || "(empty)")}</span>
              <small>${escapeHtml(quality.label)}</small>
            </li>
          `;
          }).join("")}
        </ol>
      </section>
    `;
  }).join("");
}

function renderCharts() {
  if (!state.pack || !state.bigram) return;
  const promptInfo = selectedGenerationPrompt();
  drawProbabilityBars(refs.bigramChart, state.pack.tokens, state.bigram.predict(promptInfo.prompt));
  const transitionRows = addObservedTransitionCounts(state.bigram.transitionRows(state.selectedTransitions));
  refs.bigramEvidence.innerHTML = transitionRows.slice(0, 3).map((row) => `
    <div>
      <strong>${escapeHtml(row.from)}</strong>
      <span>${row.options.map((option) => `${escapeHtml(option.to)} ${formatCount(option.count)}`).join(" · ")}</span>
    </div>
  `).join("");
  drawNgramTree(refs.transitionChart, buildNgramTreeData());

  if (!state.transformer) {
    drawMessage(refs.transformerChart, "TensorFlow.js unavailable");
    drawMessage(refs.trainingChart, "Bigram and corpus views remain available");
    drawMessage(refs.attentionChart, "Attention requires TensorFlow.js");
    drawMessage(refs.movementChart, "Weight changes require TensorFlow.js");
    return;
  }

  drawProbabilityBars(refs.transformerChart, state.pack.tokens, state.transformer.predict(promptInfo.prompt));
  drawTrainingChart(refs.trainingChart, state.history);
  const attention = state.transformer.attentionForPrompt(promptInfo.prompt);
  drawAttentionHeatmap(refs.attentionChart, attention.tokens, attention.weights);
  const parameterHeatmap = state.transformer.parameterHeatmapMatrix(8);
  drawParameterBlockHeatmap(refs.movementChart, parameterHeatmap.labels, parameterHeatmap.matrix);
}

function renderGeneratedSamples() {
  if (!state.bigramGeneration) return;
  refs.generationNote.textContent = `${state.pack.generation.count} sampled sentences per model`;
  refs.bigramGeneratedSummary.textContent = formatGenerationSummary(state.bigramGeneration.summary);
  renderGeneratedList(refs.bigramGeneratedList, state.bigramGeneration.sentences);

  if (state.transformerGeneration) {
    refs.transformerGeneratedSummary.textContent = formatGenerationSummary(state.transformerGeneration.summary);
    renderGeneratedList(refs.transformerGeneratedList, state.transformerGeneration.sentences);
  } else {
    refs.transformerGeneratedSummary.textContent = "TensorFlow.js unavailable";
    refs.transformerGeneratedList.innerHTML = `<li><span class="generated-text">Transformer generation is disabled.</span></li>`;
  }
}

function renderGeneratedList(element, sentences) {
  element.innerHTML = sentences.map((sentence) => {
    const supportBadge = sentence.seenInCorpus
      ? ""
      : sentence.localGrammar
        ? `<span class="badge inference">Good inference</span>`
        : `<span class="badge warning">Hallucination risk</span>`;
    const badges = sentence.matches
      .map((rule) => `<span class="badge">${escapeHtml(rule.label)}</span>`)
      .join("");
    return `
      <li>
        <span class="generated-text">${escapeHtml(sentence.text || "(empty)")}</span>
        <span class="generated-meta">${supportBadge}${badges}</span>
      </li>
    `;
  }).join("");
}

function formatGenerationSummary(summary) {
  return `Seen ${summary.known}/${summary.total} · local ${summary.local}/${summary.total} · pattern ${summary.signal}/${summary.total}`;
}

function renderOcclusion() {
  if (!state.transformer) {
    refs.occlusionTarget.textContent = "-";
    refs.occlusionList.innerHTML = `<li><span>—</span><div class="occlusion-bar"></div><span>—</span></li>`;
    return;
  }
  const promptInfo = selectedGenerationPrompt();
  const visible = promptInfo.prompt.filter((token) => token !== "<BOS>" && token !== "<EOS>");
  if (visible.length === 0) {
    refs.occlusionTarget.textContent = "Choose a longer start";
    refs.occlusionList.innerHTML = "";
    return;
  }

  const basePrediction = state.transformer.topPrediction(promptInfo.prompt);
  const targetIndex = state.pack.tokens.indexOf(basePrediction.token);
  const baseProbability = state.transformer.predict(promptInfo.prompt)[targetIndex] || 0;
  const rows = [];
  for (let index = 0; index < promptInfo.prompt.length; index += 1) {
    const token = promptInfo.prompt[index];
    if (token === "<BOS>" || token === "<EOS>") continue;
    const occluded = [...promptInfo.prompt];
    occluded[index] = "<BOS>";
    const occludedProbability = state.transformer.predict(occluded)[targetIndex] || 0;
    rows.push({
      token,
      drop: Math.max(0, baseProbability - occludedProbability)
    });
  }
  const maxDrop = Math.max(0.001, ...rows.map((row) => row.drop));
  refs.occlusionTarget.textContent = `Target: ${basePrediction.token}`;
  refs.occlusionList.innerHTML = rows.map((row) => `
    <li>
      <span>${escapeHtml(row.token)}</span>
      <div class="occlusion-bar"><div class="occlusion-fill" style="width: ${Math.round((row.drop / maxDrop) * 100)}%"></div></div>
      <span>${formatPercent(row.drop)}</span>
    </li>
  `).join("");
}

function selectedGenerationPrompt() {
  return state.pack.generation.prompts[state.selectedPromptIndex] || state.pack.generation.prompts[0];
}

function buildGeneratedSample(model, seedOffset) {
  const sentences = generateModelSentences(model, state.pack, { seedOffset });
  return evaluateGeneratedSentences(sentences, state.pack, state.corpusProfile);
}

function captureTransformerCheckpoint(step) {
  if (!state.transformer || state.transformerCheckpointResults.has(step)) return;
  const demo = transformerDemoConfig();
  const sentences = generateGreedyAlternatives(demo, state.pack.generation.checkpointGenerationCount ?? 3);
  state.transformerCheckpointResults.set(
    step,
    evaluateGeneratedSentences(sentences, state.pack, state.corpusProfile)
  );
}

function generateGreedyAlternatives(promptInfo, count) {
  const visiblePrompt = promptInfo.prompt.filter((token) => token !== "<BOS>" && token !== "<EOS>");
  const firstProbabilities = state.transformer.predict(promptInfo.prompt);
  const candidates = state.pack.tokens
    .map((token, index) => ({ token, probability: firstProbabilities[index] ?? 0 }))
    .filter((item) => item.token !== "<BOS>" && item.token !== "<EOS>")
    .sort((a, b) => b.probability - a.probability)
    .slice(0, count);

  return candidates.map((candidate, index) => {
    const working = [...promptInfo.prompt];
    const visibleTokens = [...visiblePrompt];
    if (candidate.token !== "<EOS>") {
      working.push(candidate.token);
      visibleTokens.push(candidate.token);
    }

    for (let step = 1; step < state.pack.generation.maxNewTokens; step += 1) {
      if ((state.pack.generation.stopTokens || []).includes(visibleTokens[visibleTokens.length - 1])) break;
      if (visibleTokens.length >= state.pack.maxSentenceTokens) break;
      const probabilities = state.transformer.predict(working);
      const nextToken = bestAllowedToken(probabilities);
      if (nextToken === "<EOS>") break;
      working.push(nextToken);
      visibleTokens.push(nextToken);
    }

    return {
      index: index + 1,
      promptLabel: promptInfo.label,
      prompt: promptInfo.prompt,
      tokens: visibleTokens
    };
  });
}

function bestAllowedToken(probabilities) {
  let bestIndex = -1;
  for (let index = 0; index < probabilities.length; index += 1) {
    const token = state.pack.tokens[index];
    if (token === "<BOS>") continue;
    if (bestIndex < 0 || probabilities[index] > probabilities[bestIndex]) {
      bestIndex = index;
    }
  }
  return state.pack.tokens[bestIndex] || "<EOS>";
}

function transformerDemoConfig() {
  return state.pack.generation.transformerDemoPrompt
    || state.pack.generation.prompts.find((item) => item.label.toLowerCase().includes("jayden"))
    || state.pack.generation.prompts[0];
}

function checkpointSteps() {
  return state.pack?.generation?.transformerCheckpoints || [5, 10, 20];
}

function nextCheckpoint() {
  return checkpointSteps().find((step) => step > state.step) ?? null;
}

function startsWithTokens(sentence, prefix) {
  if (prefix.length > sentence.length) return false;
  return prefix.every((token, index) => sentence[index] === token);
}

function checkpointSummary(sentences) {
  const usable = sentences.filter((sentence) => checkpointSentenceQuality(sentence).usable).length;
  return `fit ${usable}/${sentences.length}`;
}

function checkpointSentenceQuality(sentence) {
  const tokens = sentence.tokens;
  if (tokens.length <= 3 || hasImmediateRepeat(tokens)) {
    return { kind: "weak", label: "undertrained", usable: false };
  }
  if (containsSequence(tokens, ["drink", "water"]) || containsSequence(tokens, ["go", "study"]) || containsSequence(tokens, ["study", "with", "friends"])) {
    return { kind: "good", label: "pattern fit", usable: true };
  }
  if (containsSequence(tokens, ["don't", "drink", "juice"])) {
    return { kind: "mixed", label: "pattern + odd grammar", usable: true };
  }
  if (sentence.localGrammar) return { kind: "supported", label: "local fit", usable: true };
  return { kind: "weak", label: "unsupported", usable: false };
}

function hasImmediateRepeat(tokens) {
  return tokens.some((token, index) => index > 0 && token === tokens[index - 1]);
}

function containsSequence(tokens, sequence) {
  if (sequence.length > tokens.length) return false;
  for (let start = 0; start <= tokens.length - sequence.length; start += 1) {
    if (sequence.every((token, offset) => tokens[start + offset] === token)) return true;
  }
  return false;
}

function setTrainingButtonsDisabled(isDisabled) {
  refs.stepBtn.disabled = isDisabled;
  refs.burstBtn.disabled = isDisabled;
  refs.checkpointTrainBtn.disabled = isDisabled;
}

function formatCount(value) {
  if (!Number.isFinite(value)) return "0";
  return Number.isInteger(value) ? value : value.toFixed(1);
}

function deriveTransitionRows(pack) {
  if (Array.isArray(pack.generation.transitionRows) && pack.generation.transitionRows.length > 0) {
    return pack.generation.transitionRows;
  }
  return pack.generation.transitionRows.slice(0, 4).map((row) => ({
    from: row.from,
    to: row.to
  }));
}

function deriveMovementTokens(pack) {
  if (Array.isArray(pack.generation.movementTokens) && pack.generation.movementTokens.length > 0) {
    return pack.generation.movementTokens.slice(0, 8);
  }
  return pack.tokens.filter((token) => !token.startsWith("<")).slice(0, 8);
}

function addObservedTransitionCounts(rows) {
  const counts = new Map();
  for (const sentence of state.corpus) {
    const sequence = ["<BOS>", ...sentence, "<EOS>"];
    for (let index = 0; index < sequence.length - 1; index += 1) {
      const key = `${sequence[index]}\u0000${sequence[index + 1]}`;
      counts.set(key, (counts.get(key) || 0) + 1);
    }
  }
  return rows.map((row) => ({
    ...row,
    options: row.options.map((option) => ({
      ...option,
      count: counts.get(`${row.from}\u0000${option.to}`) || 0
    }))
  }));
}

function buildNgramTreeData() {
  const nextCounts = new Map();
  for (const sentence of state.corpus) {
    const lookupIndex = sentence.indexOf("let's");
    if (lookupIndex >= 0 && sentence[lookupIndex + 1]) {
      const token = sentence[lookupIndex + 1];
      nextCounts.set(token, (nextCounts.get(token) || 0) + 1);
    }
  }
  return {
    root: "let's",
    rootLabel: "lookup key",
    firstLabel: "next word",
    first: mapCountsToEdges(nextCounts, ["drink", "study", "play", "go"]),
    branchLabel: "",
    branch: []
  };
}

function mapCountsToEdges(countMap, preferredOrder = []) {
  const total = [...countMap.values()].reduce((sum, value) => sum + value, 0);
  const ordered = [
    ...preferredOrder.filter((token) => countMap.has(token)),
    ...[...countMap.keys()].filter((token) => !preferredOrder.includes(token)).sort()
  ];
  return ordered.map((token) => ({
    token,
    count: countMap.get(token) || 0,
    probability: total > 0 ? (countMap.get(token) || 0) / total : 0
  }));
}

function advancePresentation(direction) {
  if (direction > 0 && revealNextItem()) return;
  if (direction < 0 && hidePreviousRevealItem()) return;
  const nextIndex = adjacentSlideIndex(direction);
  if (nextIndex !== state.currentSlide) setSlide(nextIndex);
}

function setSlide(nextIndex) {
  const boundedIndex = Math.max(0, Math.min(refs.slides.length - 1, nextIndex));
  state.currentSlide = boundedIndex;
  refs.slides.forEach((slide, index) => {
    slide.classList.toggle("is-active", index === boundedIndex);
  });
  const slide = refs.slides[boundedIndex];
  refs.slideCounter.textContent = formatSlideCounter(boundedIndex);
  refs.slideSectionLabel.textContent = `${slide.dataset.section || "Slide"} | ${slide.dataset.title || ""}`;
  updateRevealState();
  updateSlideIndexCurrent();
  updateNavDisabledState();
  setIndexOpen(false);
  requestAnimationFrame(() => renderCharts());
}

function revealNextItem() {
  const items = currentRevealItems();
  const count = currentRevealCount();
  if (count >= items.length) return false;
  state.revealCounts[state.currentSlide] = count + 1;
  updateRevealState();
  updateNavDisabledState();
  return true;
}

function hidePreviousRevealItem() {
  const count = currentRevealCount();
  if (count <= 0) return false;
  state.revealCounts[state.currentSlide] = count - 1;
  updateRevealState();
  updateNavDisabledState();
  return true;
}

function updateRevealState() {
  refs.slides.forEach((slide, slideIndex) => {
    const count = state.revealCounts[slideIndex] || 0;
    Array.from(slide.querySelectorAll(".reveal")).forEach((item, itemIndex) => {
      item.classList.toggle("is-revealed", slideIndex !== state.currentSlide || itemIndex < count);
    });
  });
}

function updateNavDisabledState() {
  const indices = currentSlideGroupIndices();
  const position = indices.indexOf(state.currentSlide);
  refs.prevSlideBtn.disabled = position <= 0 && currentRevealCount() === 0;
  refs.nextSlideBtn.disabled = position >= indices.length - 1 && currentRevealCount() >= currentRevealItems().length;
}

function currentRevealItems() {
  return Array.from(refs.slides[state.currentSlide]?.querySelectorAll(".reveal") || []);
}

function currentRevealCount() {
  return state.revealCounts[state.currentSlide] || 0;
}

function populateSlideIndex() {
  const mainItems = mainSlideIndices().map((slideIndex, index) => slideIndexButtonHtml(slideIndex, index + 1));
  const backupItems = backupSlideIndices().map((slideIndex, index) => slideIndexButtonHtml(slideIndex, `B${index + 1}`));
  refs.slideIndexList.innerHTML = [
    ...mainItems,
    backupItems.length ? `<li class="index-divider">Optional demo</li>` : "",
    ...backupItems
  ].join("");
  refs.slideIndexList.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-slide-jump]");
    if (!button) return;
    setSlide(Number(button.dataset.slideJump));
  });
}

function adjacentSlideIndex(direction) {
  const indices = currentSlideGroupIndices();
  const position = indices.indexOf(state.currentSlide);
  const nextPosition = position + direction;
  if (nextPosition < 0 || nextPosition >= indices.length) return state.currentSlide;
  return indices[nextPosition];
}

function currentSlideGroupIndices() {
  return refs.slides[state.currentSlide]?.dataset.backup === "true"
    ? backupSlideIndices()
    : mainSlideIndices();
}

function mainSlideIndices() {
  return refs.slides
    .map((slide, index) => (slide.dataset.backup === "true" ? null : index))
    .filter((index) => index != null);
}

function backupSlideIndices() {
  return refs.slides
    .map((slide, index) => (slide.dataset.backup === "true" ? index : null))
    .filter((index) => index != null);
}

function formatSlideCounter(slideIndex) {
  const isBackup = refs.slides[slideIndex]?.dataset.backup === "true";
  const indices = isBackup ? backupSlideIndices() : mainSlideIndices();
  const position = indices.indexOf(slideIndex);
  return isBackup
    ? `Backup ${position + 1} / ${indices.length}`
    : `${position + 1} / ${indices.length}`;
}

function slideIndexButtonHtml(slideIndex, label) {
  const slide = refs.slides[slideIndex];
  return `
    <li>
      <button type="button" data-slide-jump="${slideIndex}">
        <span>${escapeHtml(label)}</span>
        <span>${escapeHtml(slide.dataset.title || `Slide ${slideIndex + 1}`)}</span>
      </button>
    </li>
  `;
}

function updateSlideIndexCurrent() {
  refs.slideIndexList.querySelectorAll("button[data-slide-jump]").forEach((button) => {
    button.classList.toggle("is-current", Number(button.dataset.slideJump) === state.currentSlide);
  });
}

function setIndexOpen(isOpen) {
  refs.slideIndex.hidden = !isOpen;
  refs.indexToggle.setAttribute("aria-expanded", String(isOpen));
}

function wireGlossary() {
  for (const term of refs.glossaryTerms) {
    term.addEventListener("mouseenter", () => {
      state.glossaryPinned = false;
      showGlossary(term);
    });
    term.addEventListener("mouseleave", () => {
      if (!state.glossaryPinned) hideGlossary();
    });
    term.addEventListener("focus", () => {
      state.glossaryPinned = false;
      showGlossary(term);
    });
    term.addEventListener("blur", () => {
      if (!state.glossaryPinned) hideGlossary();
    });
    term.addEventListener("click", (event) => {
      event.stopPropagation();
      const alreadyOpen = state.activeGlossaryTerm === term && !refs.glossaryPopup.hidden;
      if (alreadyOpen && state.glossaryPinned) {
        hideGlossary();
        return;
      }
      state.glossaryPinned = true;
      showGlossary(term);
    });
  }
  refs.glossaryPopup.addEventListener("click", (event) => event.stopPropagation());
  document.addEventListener("click", () => hideGlossary());
}

function showGlossary(term) {
  const definition = term.dataset.definition || "";
  refs.glossaryPopup.textContent = definition;
  refs.glossaryPopup.hidden = false;
  state.activeGlossaryTerm = term;

  const rect = term.getBoundingClientRect();
  const popupRect = refs.glossaryPopup.getBoundingClientRect();
  const margin = 12;
  const left = Math.min(
    window.innerWidth - popupRect.width - margin,
    Math.max(margin, rect.left + rect.width / 2 - popupRect.width / 2)
  );
  const below = rect.bottom + margin;
  const top = below + popupRect.height < window.innerHeight
    ? below
    : Math.max(margin, rect.top - popupRect.height - margin);
  refs.glossaryPopup.style.left = `${left}px`;
  refs.glossaryPopup.style.top = `${top}px`;
}

function hideGlossary() {
  refs.glossaryPopup.hidden = true;
  state.glossaryPinned = false;
  state.activeGlossaryTerm = null;
}

function disposeTrainingState() {
  disposeTransformerOnly();
  if (state.bigram) state.bigram = null;
}

function disposeTransformerOnly() {
  if (state.transformer) {
    state.transformer.dispose();
    state.transformer = null;
  }
  if (state.trainInputs) {
    state.trainInputs.dispose();
    state.trainInputs = null;
  }
  if (state.trainLabels) {
    state.trainLabels.dispose();
    state.trainLabels = null;
  }
}

function renderFatalError(error) {
  refs.datasetDescription.textContent = error.message;
  drawMessage(refs.bigramChart, "Setup failed");
  drawMessage(refs.transformerChart, "Setup failed");
  drawMessage(refs.trainingChart, "Setup failed");
  drawMessage(refs.attentionChart, "Setup failed");
  drawMessage(refs.transitionChart, "Setup failed");
  drawMessage(refs.movementChart, "Setup failed");
}

function setStatus(message) {
  refs.runtimeStatus.textContent = message;
}

function formatPercent(value) {
  return `${Math.round(value * 100)}%`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
