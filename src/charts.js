const COLORS = {
  ink: "#050505",
  muted: "#65716e",
  line: "#d9dee8",
  surface: "#fffdf7",
  teal: "#061a47",
  gold: "#f4c542",
  blue: "#061a47",
  rose: "#a0102a"
};

export function drawProbabilityBars(canvas, tokens, probabilities, options = {}) {
  const ctx = setupCanvas(canvas);
  const expected = options.expected;
  const items = topProbabilityItems(tokens, probabilities, expected, options.limit ?? 8);
  const width = canvas.width;
  const height = canvas.height;
  clear(ctx, width, height);

  if (!items.length) {
    drawEmpty(ctx, width, height, "No probabilities yet");
    return;
  }

  const margin = { top: 18, right: 44, bottom: 18, left: 82 };
  const rowHeight = Math.max(19, (height - margin.top - margin.bottom) / items.length);
  const barWidth = width - margin.left - margin.right;

  ctx.font = canvasFont(12, "600");
  ctx.textBaseline = "middle";
  items.forEach((item, index) => {
    const y = margin.top + index * rowHeight + rowHeight / 2;
    const fill = item.token === expected ? COLORS.gold : COLORS.teal;
    ctx.fillStyle = COLORS.muted;
    ctx.textAlign = "right";
    ctx.fillText(item.token, margin.left - 10, y);

    ctx.fillStyle = "#edf3f1";
    roundedRect(ctx, margin.left, y - 7, barWidth, 14, 6);
    ctx.fill();

    ctx.fillStyle = fill;
    roundedRect(ctx, margin.left, y - 7, Math.max(2, barWidth * item.probability), 14, 6);
    ctx.fill();

    ctx.fillStyle = COLORS.ink;
    ctx.textAlign = "left";
    ctx.fillText(`${Math.round(item.probability * 100)}%`, margin.left + barWidth + 10, y);
  });
}

export function drawTrainingChart(canvas, history) {
  const ctx = setupCanvas(canvas);
  const width = canvas.width;
  const height = canvas.height;
  clear(ctx, width, height);

  if (!history.length) {
    drawEmpty(ctx, width, height, "Training starts at step 0");
    return;
  }

  const margin = { top: 18, right: 20, bottom: 28, left: 46 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const maxStep = Math.max(1, history[history.length - 1].step);
  const maxLoss = Math.max(1, ...history.map((point) => point.loss));

  drawGrid(ctx, margin, plotWidth, plotHeight);
  drawSeries(ctx, history, {
    margin,
    plotWidth,
    plotHeight,
    maxStep,
    maxY: maxLoss,
    color: COLORS.blue,
    value: (point) => point.loss
  });
  drawSeries(ctx, history, {
    margin,
    plotWidth,
    plotHeight,
    maxStep,
    maxY: 1,
    color: COLORS.gold,
    value: (point) => point.fit
  });

  ctx.font = canvasFont(12, "700");
  ctx.textBaseline = "middle";
  ctx.fillStyle = COLORS.blue;
  ctx.fillText("Loss", margin.left, height - 12);
  ctx.fillStyle = COLORS.gold;
  ctx.fillText("Token fit", margin.left + 54, height - 12);
  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = "right";
  ctx.fillText(`step ${maxStep}`, width - margin.right, height - 12);
}

export function drawAttentionHeatmap(canvas, tokens, weights) {
  const ctx = setupCanvas(canvas);
  const width = canvas.width;
  const height = canvas.height;
  clear(ctx, width, height);

  if (!tokens.length || !weights.length) {
    drawEmpty(ctx, width, height, "Attention appears after the transformer loads");
    return;
  }

  const margin = { top: 26, right: 18, bottom: 36, left: 18 };
  const cellWidth = (width - margin.left - margin.right) / tokens.length;
  const cellHeight = Math.min(52, height - margin.top - margin.bottom);
  const y = margin.top;

  ctx.font = canvasFont(12, "700");
  ctx.textBaseline = "middle";
  ctx.textAlign = "center";
  tokens.forEach((token, index) => {
    const weight = weights[index] ?? 0;
    ctx.fillStyle = mix("#f3f6f3", "#196f6b", Math.min(1, weight * 2.5));
    ctx.fillRect(margin.left + index * cellWidth, y, cellWidth - 3, cellHeight);
    ctx.strokeStyle = "#ffffff";
    ctx.strokeRect(margin.left + index * cellWidth, y, cellWidth - 3, cellHeight);
    ctx.fillStyle = weight > 0.35 ? "#ffffff" : COLORS.ink;
    ctx.fillText(`${Math.round(weight * 100)}%`, margin.left + index * cellWidth + cellWidth / 2, y + cellHeight / 2);
    ctx.fillStyle = COLORS.muted;
    fitCanvasText(ctx, token, margin.left + index * cellWidth + cellWidth / 2, y + cellHeight + 18, cellWidth - 8);
  });
}

export function drawNgramTree(canvas, tree) {
  const ctx = setupCanvas(canvas);
  const width = canvas.width;
  const height = canvas.height;
  clear(ctx, width, height);

  if (!tree?.first?.length) {
    drawEmpty(ctx, width, height, "N-gram tree appears after the corpus loads");
    return;
  }

  const hasBranch = Array.isArray(tree.branch) && tree.branch.length > 0;
  const root = { x: width * 0.18, y: height * 0.5, w: 118, h: 46, label: tree.root || "BEGIN" };
  const firstX = hasBranch ? width * 0.43 : width * 0.68;
  const branchX = width * 0.76;
  const firstNodes = layoutNodes(tree.first, firstX, height, 54);
  const jaydenNode = firstNodes.find((node) => node.token === "Jayden,") || firstNodes[0];
  const branchNodes = layoutNodes(tree.branch || [], branchX, height, 44);

  ctx.font = canvasFont(12, "900");
  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = "center";
  ctx.fillText(tree.rootLabel || "beginning", root.x, 24);
  ctx.fillText(tree.firstLabel || "first word", firstX, 24);
  if (hasBranch) ctx.fillText(tree.branchLabel || "next word", branchX, 24);

  drawTreeNode(ctx, root.x, root.y, root.w, root.h, root.label, COLORS.blue, true);

  firstNodes.forEach((node) => {
    drawTreeEdge(ctx, root.x + root.w / 2, root.y, node.x - node.w / 2, node.y, node.probability);
    drawTreeNode(ctx, node.x, node.y, node.w, node.h, `${node.token}\n${node.count}`, node.token === "Jayden" ? COLORS.gold : COLORS.blue, false);
  });

  if (hasBranch) {
    branchNodes.forEach((node) => {
      drawTreeEdge(ctx, jaydenNode.x + jaydenNode.w / 2, jaydenNode.y, node.x - node.w / 2, node.y, node.probability);
      drawTreeNode(ctx, node.x, node.y, node.w, node.h, `${node.token}\n${node.count}`, node.token === "good" ? COLORS.rose : COLORS.blue, false);
    });
  }

  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = "left";
  ctx.font = canvasFont(11, "800");
  ctx.fillText("edge labels = observed percentages in the generated corpus", 16, height - 12);
}

export function drawTransitionRows(canvas, rows) {
  const ctx = setupCanvas(canvas);
  const width = canvas.width;
  const height = canvas.height;
  clear(ctx, width, height);

  if (!rows.length) {
    drawEmpty(ctx, width, height, "No selected rows");
    return;
  }

  const margin = { top: 18, right: 18, bottom: 20, left: 82 };
  const optionCount = Math.max(...rows.map((row) => row.options.length));
  const groupHeight = (height - margin.top - margin.bottom) / rows.length;
  const optionHeight = Math.max(17, groupHeight / Math.max(1, optionCount));
  const branchWidth = Math.min(46, Math.max(24, (width - margin.left - margin.right) * 0.12));
  const labelX = margin.left + branchWidth;
  const labelWidth = Math.min(128, Math.max(96, (width - margin.left - margin.right) * 0.26));
  const barX = labelX + labelWidth;
  const barWidth = width - barX - margin.right;

  ctx.font = canvasFont(12, "700");
  ctx.textBaseline = "middle";
  rows.forEach((row, rowIndex) => {
    const baseY = margin.top + rowIndex * groupHeight;
    const centerY = baseY + groupHeight / 2;
    ctx.fillStyle = COLORS.ink;
    ctx.textAlign = "right";
    fitCanvasText(ctx, row.from, margin.left - 14, centerY, margin.left - 18);
    ctx.strokeStyle = COLORS.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(margin.left - 4, centerY);
    ctx.lineTo(margin.left + branchWidth - 10, centerY);
    ctx.stroke();
    row.options.forEach((option, optionIndex) => {
      const y = baseY + optionIndex * optionHeight + optionHeight / 2;
      const fill = optionIndex % 2 === 0 ? COLORS.blue : COLORS.rose;
      ctx.strokeStyle = COLORS.line;
      ctx.beginPath();
      ctx.moveTo(margin.left + branchWidth - 10, centerY);
      ctx.lineTo(labelX - 8, y);
      ctx.stroke();
      const label = `${option.to}  n=${formatChartCount(option.count)}`;
      ctx.fillStyle = COLORS.ink;
      ctx.textAlign = "left";
      fitCanvasText(ctx, label, labelX, y, labelWidth - 8);
      ctx.fillStyle = "#edf3f1";
      roundedRect(ctx, barX, y - 6, barWidth, 12, 6);
      ctx.fill();
      ctx.fillStyle = fill;
      roundedRect(ctx, barX, y - 6, Math.max(2, barWidth * option.probability), 12, 6);
      ctx.fill();
    });
  });

  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = "left";
  ctx.font = canvasFont(11, "700");
  ctx.fillText("counts from corpus + smoothing -> probabilities", margin.left, height - 8);
}

function layoutNodes(edges, x, height, minGap) {
  const count = Math.max(1, edges.length);
  const top = 54;
  const bottom = height - 46;
  const usable = Math.max(minGap * (count - 1), bottom - top);
  const startY = (height - usable) / 2;
  return edges.map((edge, index) => ({
    ...edge,
    x,
    y: count === 1 ? height / 2 : startY + (usable / (count - 1)) * index,
    w: 106,
    h: 38
  }));
}

function drawTreeNode(ctx, x, y, width, height, label, color, isSolid) {
  ctx.fillStyle = isSolid ? color : "#ffffff";
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  roundedRect(ctx, x - width / 2, y - height / 2, width, height, 8);
  ctx.fill();
  ctx.stroke();

  const lines = String(label).split("\n");
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  lines.forEach((line, index) => {
    ctx.fillStyle = isSolid ? "#ffffff" : index === 0 ? COLORS.ink : COLORS.muted;
    ctx.font = canvasFont(index === 0 ? 13 : 10, index === 0 ? "900" : "800");
    ctx.fillText(line, x, y + (index - (lines.length - 1) / 2) * 14);
  });
}

function drawTreeEdge(ctx, startX, startY, endX, endY, probability) {
  const midX = (startX + endX) / 2;
  ctx.strokeStyle = COLORS.line;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(startX, startY);
  ctx.bezierCurveTo(midX, startY, midX, endY, endX, endY);
  ctx.stroke();

  ctx.fillStyle = "#ffffff";
  roundedRect(ctx, midX - 23, (startY + endY) / 2 - 11, 46, 22, 11);
  ctx.fill();
  ctx.strokeStyle = COLORS.gold;
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = COLORS.rose;
  ctx.font = canvasFont(11, "900");
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(`${Math.round(probability * 100)}%`, midX, (startY + endY) / 2);
}

export function drawMovementChart(canvas, movements) {
  const ctx = setupCanvas(canvas);
  const width = canvas.width;
  const height = canvas.height;
  clear(ctx, width, height);

  if (!movements.length) {
    drawEmpty(ctx, width, height, "Parameter movement appears after reset");
    return;
  }

  const margin = { top: 18, right: 48, bottom: 20, left: 82 };
  const rowHeight = Math.max(20, (height - margin.top - margin.bottom) / movements.length);
  const maxValue = Math.max(0.001, ...movements.flatMap((item) => [item.embedding, item.output]));
  const barWidth = width - margin.left - margin.right;

  ctx.font = canvasFont(12, "700");
  ctx.textBaseline = "middle";
  movements.forEach((item, index) => {
    const y = margin.top + index * rowHeight + rowHeight / 2;
    ctx.fillStyle = COLORS.ink;
    ctx.textAlign = "right";
    ctx.fillText(item.token, margin.left - 12, y);
    drawTinyBar(ctx, margin.left, y - 8, barWidth, 6, item.embedding / maxValue, COLORS.teal);
    drawTinyBar(ctx, margin.left, y + 3, barWidth, 6, item.output / maxValue, COLORS.rose);
  });

  ctx.textAlign = "left";
  ctx.fillStyle = COLORS.teal;
  ctx.fillText("embedding", margin.left, height - 9);
  ctx.fillStyle = COLORS.rose;
  ctx.fillText("output", margin.left + 86, height - 9);
}

export function drawWeightDeltaHeatmap(canvas, tokens, matrix) {
  const ctx = setupCanvas(canvas);
  const width = canvas.width;
  const height = canvas.height;
  clear(ctx, width, height);

  if (!matrix.length) {
    drawEmpty(ctx, width, height, "Weight changes appear after the model loads");
    return;
  }

  const margin = { top: 28, right: 18, bottom: 24, left: 76 };
  const rowCount = matrix.length;
  const columnCount = matrix[0].length;
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const cellWidth = plotWidth / columnCount;
  const cellHeight = plotHeight / rowCount;
  const maxAbs = Math.max(0.0001, ...matrix.flat().map((value) => Math.abs(value)));

  ctx.font = canvasFont(10, "700");
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let column = 0; column < columnCount; column += 1) {
    ctx.fillStyle = COLORS.muted;
    ctx.fillText(`d${column + 1}`, margin.left + column * cellWidth + cellWidth / 2, margin.top - 13);
  }

  matrix.forEach((row, rowIndex) => {
    const y = margin.top + rowIndex * cellHeight;
    ctx.fillStyle = COLORS.muted;
    ctx.textAlign = "right";
    fitCanvasText(ctx, tokens[rowIndex], margin.left - 8, y + cellHeight / 2, margin.left - 12);
    row.forEach((value, columnIndex) => {
      const intensity = Math.min(1, Math.abs(value) / maxAbs);
      const color = value >= 0
        ? mix("#fbfcfa", COLORS.blue, intensity)
        : mix("#fbfcfa", COLORS.rose, intensity);
      ctx.fillStyle = color;
      ctx.fillRect(margin.left + columnIndex * cellWidth, y, Math.max(1, cellWidth - 1), Math.max(1, cellHeight - 1));
    });
  });

  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = "left";
  ctx.font = canvasFont(11, "700");
  ctx.fillText("blue = increased from random start; rose = decreased", margin.left, height - 8);
}

export function drawParameterBlockHeatmap(canvas, labels, matrix) {
  const ctx = setupCanvas(canvas);
  const width = canvas.width;
  const height = canvas.height;
  clear(ctx, width, height);

  if (!matrix.length) {
    drawEmpty(ctx, width, height, "Parameter changes appear after the model loads");
    return;
  }

  const rowCount = matrix.length;
  const columnCount = matrix[0]?.length ?? 0;
  const margin = { top: 28, right: 16, bottom: 34, left: 104 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const cellWidth = plotWidth / Math.max(1, columnCount);
  const cellHeight = plotHeight / Math.max(1, rowCount);
  const maxAbs = Math.max(0.0001, ...matrix.flat().map((value) => Math.abs(value)));

  ctx.font = canvasFont(10, "800");
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let column = 0; column < columnCount; column += 1) {
    ctx.fillStyle = COLORS.muted;
    ctx.fillText(`c${column + 1}`, margin.left + column * cellWidth + cellWidth / 2, margin.top - 13);
  }

  matrix.forEach((row, rowIndex) => {
    const y = margin.top + rowIndex * cellHeight;
    ctx.fillStyle = COLORS.ink;
    ctx.textAlign = "right";
    fitCanvasText(ctx, labels[rowIndex] || `row ${rowIndex + 1}`, margin.left - 9, y + cellHeight / 2, margin.left - 16);
    row.forEach((value, columnIndex) => {
      const intensity = Math.min(1, Math.abs(value) / maxAbs);
      const color = value >= 0
        ? mix("#fbfcfa", COLORS.blue, intensity)
        : mix("#fbfcfa", COLORS.rose, intensity);
      ctx.fillStyle = color;
      ctx.fillRect(
        margin.left + columnIndex * cellWidth,
        y,
        Math.max(1, cellWidth - 1),
        Math.max(1, cellHeight - 1)
      );
    });
  });

  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = "left";
  ctx.font = canvasFont(11, "700");
  ctx.fillText("chunks of weights; blue/rose = movement direction", margin.left, height - 11);
}

export function drawParameterGroupMovements(canvas, groups) {
  const ctx = setupCanvas(canvas);
  const width = canvas.width;
  const height = canvas.height;
  clear(ctx, width, height);

  if (!groups.length) {
    drawEmpty(ctx, width, height, "Parameter movement appears after the model loads");
    return;
  }

  const margin = { top: 20, right: 84, bottom: 28, left: 120 };
  const rowHeight = Math.max(24, (height - margin.top - margin.bottom) / groups.length);
  const maxMovement = Math.max(0.001, ...groups.map((group) => group.movement));
  const barWidth = width - margin.left - margin.right;

  ctx.font = canvasFont(12, "800");
  ctx.textBaseline = "middle";
  groups.forEach((group, index) => {
    const y = margin.top + index * rowHeight + rowHeight / 2;
    const fraction = group.movement / maxMovement;
    const fill = index === 2 ? COLORS.gold : index === 4 ? COLORS.rose : COLORS.blue;

    ctx.fillStyle = COLORS.ink;
    ctx.textAlign = "right";
    fitCanvasText(ctx, group.label, margin.left - 12, y, margin.left - 18);

    ctx.fillStyle = "#f2f2f2";
    roundedRect(ctx, margin.left, y - 8, barWidth, 16, 8);
    ctx.fill();

    ctx.fillStyle = fill;
    roundedRect(ctx, margin.left, y - 8, Math.max(2, barWidth * fraction), 16, 8);
    ctx.fill();

    ctx.fillStyle = COLORS.muted;
    ctx.textAlign = "left";
    ctx.fillText(`${group.count.toLocaleString()} params`, margin.left + barWidth + 10, y);
  });

  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = "left";
  ctx.font = canvasFont(11, "700");
  ctx.fillText("movement from random start", margin.left, height - 9);
}

export function drawMessage(canvas, message) {
  const ctx = setupCanvas(canvas);
  clear(ctx, canvas.width, canvas.height);
  drawEmpty(ctx, canvas.width, canvas.height, message);
}

function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(240, Math.floor(rect.width || 240));
  const height = Math.max(120, Math.floor(rect.height || 160));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  return ctx;
}

function clear(ctx, width, height) {
  const cssWidth = width;
  const cssHeight = height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = COLORS.surface;
  ctx.fillRect(0, 0, cssWidth, cssHeight);
}

function drawEmpty(ctx, width, height, message) {
  ctx.fillStyle = COLORS.muted;
  ctx.font = canvasFont(13, "700");
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(message, width / 2, height / 2);
}

function topProbabilityItems(tokens, probabilities, expected, limit) {
  const items = tokens
    .map((token, index) => ({ token, probability: probabilities[index] ?? 0 }))
    .filter((item) => item.token !== "<BOS>" && item.token !== "<EOS>")
    .sort((a, b) => b.probability - a.probability)
    .slice(0, limit);

  if (expected && !items.some((item) => item.token === expected)) {
    const expectedIndex = tokens.indexOf(expected);
    if (expectedIndex >= 0) {
      items[items.length - 1] = { token: expected, probability: probabilities[expectedIndex] ?? 0 };
    }
  }
  return items.sort((a, b) => b.probability - a.probability);
}

function drawGrid(ctx, margin, width, height) {
  ctx.strokeStyle = COLORS.line;
  ctx.lineWidth = 1;
  for (let index = 0; index <= 4; index += 1) {
    const y = margin.top + (height / 4) * index;
    ctx.beginPath();
    ctx.moveTo(margin.left, y);
    ctx.lineTo(margin.left + width, y);
    ctx.stroke();
  }
}

function drawSeries(ctx, history, options) {
  const { margin, plotWidth, plotHeight, maxStep, maxY, color, value } = options;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  history.forEach((point, index) => {
    const x = margin.left + (point.step / maxStep) * plotWidth;
    const y = margin.top + plotHeight - (value(point) / maxY) * plotHeight;
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function drawTinyBar(ctx, x, y, width, height, fraction, color) {
  ctx.fillStyle = "#edf3f1";
  roundedRect(ctx, x, y, width, height, height / 2);
  ctx.fill();
  ctx.fillStyle = color;
  roundedRect(ctx, x, y, Math.max(2, width * Math.max(0, Math.min(1, fraction))), height, height / 2);
  ctx.fill();
}

function roundedRect(ctx, x, y, width, height, radius) {
  const safeRadius = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + safeRadius, y);
  ctx.arcTo(x + width, y, x + width, y + height, safeRadius);
  ctx.arcTo(x + width, y + height, x, y + height, safeRadius);
  ctx.arcTo(x, y + height, x, y, safeRadius);
  ctx.arcTo(x, y, x + width, y, safeRadius);
  ctx.closePath();
}

function fitCanvasText(ctx, text, x, y, maxWidth) {
  if (ctx.measureText(text).width <= maxWidth) {
    ctx.fillText(text, x, y);
    return;
  }
  let trimmed = text;
  while (trimmed.length > 1 && ctx.measureText(`${trimmed}...`).width > maxWidth) {
    trimmed = trimmed.slice(0, -1);
  }
  ctx.fillText(`${trimmed}...`, x, y);
}

function canvasFont(size, weight = "400") {
  return `${weight} ${size}px ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
}

function formatChartCount(value) {
  if (!Number.isFinite(value)) return "0";
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

function mix(from, to, amount) {
  const a = hexToRgb(from);
  const b = hexToRgb(to);
  const t = Math.max(0, Math.min(1, amount));
  const r = Math.round(a.r + (b.r - a.r) * t);
  const g = Math.round(a.g + (b.g - a.g) * t);
  const bl = Math.round(a.b + (b.b - a.b) * t);
  return `rgb(${r}, ${g}, ${bl})`;
}

function hexToRgb(hex) {
  const clean = hex.replace("#", "");
  return {
    r: parseInt(clean.slice(0, 2), 16),
    g: parseInt(clean.slice(2, 4), 16),
    b: parseInt(clean.slice(4, 6), 16)
  };
}
