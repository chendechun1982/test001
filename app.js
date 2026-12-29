"use strict";

// A two-input, six-hidden-unit neural network trained with backpropagation.
const HIDDEN = 6;
const SAMPLE_COUNT = 160;
const decisionCanvas = document.getElementById("decisionCanvas");
const lossCanvas = document.getElementById("lossCanvas");
const decisionContext = decisionCanvas.getContext("2d");
const lossContext = lossCanvas.getContext("2d");
const elements = Object.fromEntries(
  ["epoch", "accuracy", "loss", "status", "trainButton", "trainText", "trainIcon", "stepButton", "resetButton", "learningRate", "rateValue", "chartEmpty", "prediction"].map(id => [id, document.getElementById(id)])
);

// A fixed dataset makes before/after comparisons meaningful.
function makeSamples() {
  let seed = 3917;
  const random = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  return Array.from({ length: SAMPLE_COUNT }, (_, i) => {
    const quadrant = i % 4;
    const x = (quadrant & 1 ? 1 : -1) * (0.18 + random() * 0.77);
    const y = (quadrant & 2 ? 1 : -1) * (0.18 + random() * 0.77);
    return { x, y, label: x * y > 0 ? 1 : 0 };
  });
}

const samples = makeSamples();
let model;
let epoch;
let history;
let running = false;
let animationFrame = null;
let selectedPoint = null;

function resetModel() {
  stopTraining();
  model = {
    hidden: Array.from({ length: HIDDEN }, () => ({
      wx: (Math.random() * 2 - 1) * 1.2,
      wy: (Math.random() * 2 - 1) * 1.2,
      bias: (Math.random() * 2 - 1) * 0.5,
      out: (Math.random() * 2 - 1) * 1.2
    })),
    bias: 0
  };
  epoch = 0;
  history = [];
  selectedPoint = null;
  elements.prediction.innerHTML = "<span>✧</span> 点击上方任意位置，测试模型的判断";
  render();
}

function predict(x, y) {
  const activations = model.hidden.map(n => Math.tanh(n.wx * x + n.wy * y + n.bias));
  const z = model.hidden.reduce((sum, n, i) => sum + n.out * activations[i], model.bias);
  return { activations, probability: 1 / (1 + Math.exp(-z)) };
}

function trainEpoch(rate) {
  // Batch gradient descent on binary cross-entropy.
  const gradients = model.hidden.map(() => ({ wx: 0, wy: 0, bias: 0, out: 0 }));
  let outputBias = 0;
  for (const sample of samples) {
    const { activations, probability } = predict(sample.x, sample.y);
    const error = probability - sample.label;
    outputBias += error;
    model.hidden.forEach((n, i) => {
      const hiddenError = error * n.out * (1 - activations[i] ** 2);
      gradients[i].wx += hiddenError * sample.x;
      gradients[i].wy += hiddenError * sample.y;
      gradients[i].bias += hiddenError;
      gradients[i].out += error * activations[i];
    });
  }
  model.hidden.forEach((n, i) => {
    for (const key of ["wx", "wy", "bias", "out"]) n[key] -= rate * gradients[i][key] / samples.length;
  });
  model.bias -= rate * outputBias / samples.length;
  epoch++;
}

function metrics() {
  let correct = 0;
  let loss = 0;
  for (const sample of samples) {
    const probability = predict(sample.x, sample.y).probability;
    if ((probability >= 0.5 ? 1 : 0) === sample.label) correct++;
    const safeProbability = Math.max(1e-12, Math.min(1 - 1e-12, probability));
    loss -= sample.label * Math.log(safeProbability) + (1 - sample.label) * Math.log(1 - safeProbability);
  }
  return { accuracy: correct / samples.length, loss: loss / samples.length };
}

function trainBatch(count) {
  const rate = Number(elements.learningRate.value);
  for (let i = 0; i < count; i++) trainEpoch(rate);
  const result = metrics();
  history.push({ epoch, loss: result.loss });
  if (history.length > 2000) history = history.filter((_, i) => i % 2 === 0);
  render(result);
}

function tick() {
  if (!running) return;
  trainBatch(10);
  animationFrame = requestAnimationFrame(tick);
}

function stopTraining() {
  running = false;
  if (animationFrame !== null) cancelAnimationFrame(animationFrame);
  animationFrame = null;
  elements.trainText.textContent = "开始训练";
  elements.trainIcon.textContent = "▶";
  elements.status.classList.remove("running");
  elements.status.innerHTML = "<i></i> " + (typeof epoch === "number" && epoch > 0 ? "已暂停" : "等待训练");
}

function drawDecision() {
  const size = decisionCanvas.width;
  const cell = 10;
  for (let py = 0; py < size; py += cell) {
    for (let px = 0; px < size; px += cell) {
      const probability = predict((px + cell / 2) / size * 2 - 1, 1 - (py + cell / 2) / size * 2).probability;
      const t = probability;
      const red = Math.round(224 + 29 * t);
      const green = Math.round(233 - 9 * t);
      const blue = Math.round(253 - 20 * t);
      decisionContext.fillStyle = `rgb(${red},${green},${blue})`;
      decisionContext.fillRect(px, py, cell, cell);
    }
  }
  decisionContext.strokeStyle = "rgba(255,255,255,.55)";
  decisionContext.lineWidth = 1;
  for (let i = 1; i < 6; i++) {
    const p = i * size / 6;
    decisionContext.beginPath();
    decisionContext.moveTo(p, 0); decisionContext.lineTo(p, size);
    decisionContext.moveTo(0, p); decisionContext.lineTo(size, p);
    decisionContext.stroke();
  }
  for (const sample of samples) {
    const x = (sample.x + 1) / 2 * size;
    const y = (1 - sample.y) / 2 * size;
    decisionContext.beginPath();
    decisionContext.arc(x, y, 5, 0, Math.PI * 2);
    decisionContext.fillStyle = sample.label ? "#ee8d80" : "#7e9fe7";
    decisionContext.fill();
    decisionContext.strokeStyle = "#fff";
    decisionContext.lineWidth = 2;
    decisionContext.stroke();
  }
  if (selectedPoint) {
    const x = (selectedPoint.x + 1) / 2 * size;
    const y = (1 - selectedPoint.y) / 2 * size;
    decisionContext.beginPath();
    decisionContext.arc(x, y, 10, 0, Math.PI * 2);
    decisionContext.strokeStyle = "#283047";
    decisionContext.lineWidth = 3;
    decisionContext.stroke();
    const probability = predict(selectedPoint.x, selectedPoint.y).probability;
    elements.prediction.innerHTML = `<span>✧</span> 预测为 <strong>${probability >= 0.5 ? "珊瑚色" : "蓝色"}</strong> · 珊瑚色概率 ${(probability * 100).toFixed(1)}%`;
  }
}

function drawLoss() {
  const w = lossCanvas.width, h = lossCanvas.height;
  lossContext.clearRect(0, 0, w, h);
  elements.chartEmpty.hidden = history.length > 0;
  if (!history.length) return;
  const maxLoss = Math.max(0.7, ...history.map(p => p.loss)) * 1.05;
  const maxEpoch = Math.max(10, epoch);
  lossContext.beginPath();
  history.forEach((p, i) => {
    const x = p.epoch / maxEpoch * (w - 4) + 2;
    const y = h - 4 - p.loss / maxLoss * (h - 8);
    if (i === 0) lossContext.moveTo(x, y); else lossContext.lineTo(x, y);
  });
  lossContext.strokeStyle = "#8878ea";
  lossContext.lineWidth = 3;
  lossContext.stroke();
}

function render(result = metrics()) {
  elements.epoch.textContent = epoch.toLocaleString("zh-CN");
  elements.accuracy.textContent = `${(result.accuracy * 100).toFixed(1)}%`;
  elements.loss.textContent = result.loss.toFixed(3);
  drawDecision();
  drawLoss();
}

function drawNetwork() {
  const ns = "http://www.w3.org/2000/svg";
  const layers = [[{ x: 45, y: 35 }, { x: 45, y: 77 }], Array.from({ length: HIDDEN }, (_, i) => ({ x: 180, y: 11 + i * 18 })), [{ x: 315, y: 56 }]];
  const lines = document.getElementById("networkLines");
  const nodes = document.getElementById("networkNodes");
  for (let layer = 0; layer < layers.length - 1; layer++) {
    for (const a of layers[layer]) for (const b of layers[layer + 1]) {
      const line = document.createElementNS(ns, "line");
      for (const [key, value] of Object.entries({ x1: a.x, y1: a.y, x2: b.x, y2: b.y, stroke: "#d8d2f6", "stroke-width": "1" })) line.setAttribute(key, value);
      lines.appendChild(line);
    }
  }
  layers.forEach((layer, i) => layer.forEach(point => {
    const circle = document.createElementNS(ns, "circle");
    for (const [key, value] of Object.entries({ cx: point.x, cy: point.y, r: i === 1 ? 6 : 8, fill: i === 0 ? "#a99bf3" : i === 1 ? "#fff" : "#ef9b8e", stroke: i === 1 ? "#9d90ed" : "#fff", "stroke-width": "2" })) circle.setAttribute(key, value);
    nodes.appendChild(circle);
  }));
}

elements.trainButton.addEventListener("click", () => {
  if (running) { stopTraining(); return; }
  running = true;
  elements.trainText.textContent = "暂停训练";
  elements.trainIcon.textContent = "Ⅱ";
  elements.status.classList.add("running");
  elements.status.innerHTML = "<i></i> 训练中";
  animationFrame = requestAnimationFrame(tick);
});
elements.stepButton.addEventListener("click", () => {
  stopTraining();
  trainBatch(10);
  elements.status.innerHTML = "<i></i> 已暂停";
});
elements.resetButton.addEventListener("click", resetModel);
elements.learningRate.addEventListener("input", () => { elements.rateValue.textContent = Number(elements.learningRate.value).toFixed(2); });
decisionCanvas.addEventListener("click", event => {
  const rect = decisionCanvas.getBoundingClientRect();
  selectedPoint = { x: (event.clientX - rect.left) / rect.width * 2 - 1, y: 1 - (event.clientY - rect.top) / rect.height * 2 };
  drawDecision();
});
drawNetwork();
resetModel();
