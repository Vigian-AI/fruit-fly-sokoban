const state = {
  levels: [],
  levelMap: {},
  currentLevelName: "level01",
  playMode: "manual", // "manual" | "agent"
  networkMode: "lightweight",
  checkpoints: {},
  hasConnectome: false,

  // Active board state
  player: { row: 0, col: 0 },
  boxes: [],
  facing: "DOWN",
  history: [],
  steps: 0,
  pushes: 0,
  won: false,
  deadlocked: false,

  // Progress badges
  manualSolved: new Set(),
  evalResults: {},

  // Agent loop
  agentRunning: false,
  agentTimer: null,
  agentBusy: false,
  speedMs: 180,
};

const DIRS = {
  UP: { dr: -1, dc: 0 },
  DOWN: { dr: 1, dc: 0 },
  LEFT: { dr: 0, dc: -1 },
  RIGHT: { dr: 0, dc: 1 },
};

const $ = (id) => document.getElementById(id);

function showToast(msg, duration = 2800) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), duration);
}

function posKey(r, c) {
  return `${r},${c}`;
}

function currentLevel() {
  return state.levelMap[state.currentLevelName];
}

function buildLookup(list) {
  const set = new Set();
  for (const p of list) set.add(posKey(p.row, p.col));
  return set;
}

function cloneState() {
  return {
    player: { ...state.player },
    boxes: state.boxes.map((b) => ({ ...b })),
    facing: state.facing,
    steps: state.steps,
    pushes: state.pushes,
  };
}

function checkWon(lvl, boxes) {
  const targets = lvl._targetSet;
  return boxes.length > 0 && boxes.every((b) => targets.has(posKey(b.row, b.col)));
}

function checkDeadlocked(lvl, boxes) {
  const walls = lvl._wallSet;
  const targets = lvl._targetSet;
  for (const b of boxes) {
    if (targets.has(posKey(b.row, b.col))) continue;
    const upOrDown = walls.has(posKey(b.row - 1, b.col)) || walls.has(posKey(b.row + 1, b.col));
    const leftOrRight = walls.has(posKey(b.row, b.col - 1)) || walls.has(posKey(b.row, b.col + 1));
    if (upOrDown && leftOrRight) return true;
  }
  return false;
}

function loadLevel(name) {
  stopAgentLoop();
  const lvl = state.levelMap[name];
  if (!lvl) return;
  state.currentLevelName = name;
  state.player = { ...lvl.initial_player };
  state.boxes = lvl.initial_boxes.map((b) => ({ ...b }));
  state.facing = "DOWN";
  state.history = [];
  state.steps = 0;
  state.pushes = 0;
  state.won = checkWon(lvl, state.boxes);
  state.deadlocked = checkDeadlocked(lvl, state.boxes);

  $("current-level-title").textContent = lvl.name;
  $("current-level-size").textContent = `${lvl.width}×${lvl.height}`;
  hideOverlay();
  resetBrainDisplay();
  renderLevelList();
  updateStats();
  drawBoard();
}

function moveManual(dirName) {
  if (state.playMode !== "manual" || state.won) return;
  const d = DIRS[dirName];
  if (!d) return;
  const lvl = currentLevel();
  const nr = state.player.row + d.dr;
  const nc = state.player.col + d.dc;
  if (lvl._wallSet.has(posKey(nr, nc))) {
    state.facing = dirName;
    drawBoard();
    return;
  }

  const boxIdx = state.boxes.findIndex((b) => b.row === nr && b.col === nc);
  let pushed = false;
  if (boxIdx >= 0) {
    const br = nr + d.dr;
    const bc = nc + d.dc;
    const blockedWall = lvl._wallSet.has(posKey(br, bc));
    const blockedBox = state.boxes.some((b) => b.row === br && b.col === bc);
    if (blockedWall || blockedBox) {
      state.facing = dirName;
      drawBoard();
      return;
    }
    state.history.push(cloneState());
    state.boxes[boxIdx] = { row: br, col: bc };
    pushed = true;
  } else {
    state.history.push(cloneState());
  }

  state.player = { row: nr, col: nc };
  state.facing = dirName;
  state.steps += 1;
  if (pushed) state.pushes += 1;
  state.won = checkWon(lvl, state.boxes);
  state.deadlocked = checkDeadlocked(lvl, state.boxes);

  if (state.won) {
    state.manualSolved.add(lvl.name);
    renderLevelList();
    showOverlay("🎉", `${lvl.name} Selesai!`, `Berhasil dalam ${state.steps} langkah (${state.pushes} dorongan).`);
  }

  updateStats();
  drawBoard();
}

function undoManual() {
  if (state.playMode !== "manual" || state.history.length === 0) return;
  const prev = state.history.pop();
  state.player = prev.player;
  state.boxes = prev.boxes;
  state.facing = prev.facing;
  state.steps = prev.steps;
  state.pushes = prev.pushes;
  const lvl = currentLevel();
  state.won = checkWon(lvl, state.boxes);
  state.deadlocked = checkDeadlocked(lvl, state.boxes);
  hideOverlay();
  updateStats();
  drawBoard();
}

function updateStats() {
  const lvl = currentLevel();
  const onTarget = state.boxes.filter((b) => lvl._targetSet.has(posKey(b.row, b.col))).length;
  $("stat-steps").textContent = String(state.steps);
  $("stat-pushes").textContent = String(state.pushes);
  $("stat-boxes").textContent = `${onTarget}/${state.boxes.length}`;

  const statusEl = $("stat-status");
  statusEl.className = "";
  if (state.won) {
    statusEl.textContent = "Menang ✓";
    statusEl.classList.add("status-won");
  } else if (state.deadlocked) {
    statusEl.textContent = "Deadlock!";
    statusEl.classList.add("status-deadlock");
  } else {
    statusEl.textContent = state.agentRunning ? "Agen Berjalan" : "Bermain";
    statusEl.classList.add("status-playing");
  }
}

function showOverlay(emoji, title, text) {
  $("overlay-emoji").textContent = emoji;
  $("overlay-title").textContent = title;
  $("overlay-text").textContent = text;
  $("board-overlay").classList.remove("hidden");
}

function hideOverlay() {
  $("board-overlay").classList.add("hidden");
}

function renderLevelList() {
  const container = $("level-list");
  container.innerHTML = "";
  let totalSolved = 0;

  for (const lvl of state.levels) {
    const manualDone = state.manualSolved.has(lvl.name);
    const evalRes = state.evalResults[lvl.name];
    const agentDone = evalRes && evalRes.success;
    if (manualDone || agentDone) totalSolved++;

    const btn = document.createElement("button");
    btn.className = "level-item" + (lvl.name === state.currentLevelName ? " active" : "");
    btn.innerHTML = `
      <div>
        <div class="lvl-name">${lvl.name}</div>
        <div class="lvl-meta">${lvl.width}×${lvl.height} · ${lvl.boxes_count} box</div>
      </div>
      <div class="lvl-badges">
        ${manualDone ? '<span title="Selesai manual">🎮</span>' : ""}
        ${agentDone ? '<span title="Selesai agen RL">🤖</span>' : ""}
      </div>
    `;
    btn.addEventListener("click", () => loadLevel(lvl.name));
    container.appendChild(btn);
  }
  $("solved-summary").textContent = `${totalSolved}/${state.levels.length}`;
}

function drawBoard() {
  const lvl = currentLevel();
  if (!lvl) return;
  const canvas = $("board-canvas");
  const ctx = canvas.getContext("2d");

  const maxW = 540;
  const maxH = 420;
  const tile = Math.max(34, Math.min(64, Math.floor(Math.min(maxW / lvl.width, maxH / lvl.height))));
  canvas.width = lvl.width * tile;
  canvas.height = lvl.height * tile;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Compute reachable interior floor so exterior void stays dark
  const boxMap = new Map();
  for (const b of state.boxes) boxMap.set(posKey(b.row, b.col), true);

  for (let r = 0; r < lvl.height; r++) {
    for (let c = 0; c < lvl.width; c++) {
      const x = c * tile;
      const y = r * tile;
      const key = posKey(r, c);
      const isWall = lvl._wallSet.has(key);
      const isTarget = lvl._targetSet.has(key);

      if (isWall) {
        // Wall brick tile
        ctx.fillStyle = "#243149";
        ctx.fillRect(x, y, tile, tile);
        ctx.fillStyle = "#314261";
        ctx.fillRect(x + 2, y + 2, tile - 4, tile - 6);
        ctx.strokeStyle = "#162033";
        ctx.lineWidth = 2;
        ctx.strokeRect(x + 1, y + 1, tile - 2, tile - 2);
      } else {
        // Floor tile
        ctx.fillStyle = (r + c) % 2 === 0 ? "#121a29" : "#151f30";
        ctx.fillRect(x, y, tile, tile);

        if (isTarget) {
          ctx.save();
          ctx.beginPath();
          ctx.arc(x + tile / 2, y + tile / 2, tile * 0.22, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
          ctx.fill();
          ctx.lineWidth = 2.5;
          ctx.strokeStyle = "#38bdf8";
          ctx.stroke();
          ctx.restore();
        }
      }

      if (boxMap.has(key)) {
        const pad = Math.floor(tile * 0.12);
        const sz = tile - pad * 2;
        const onTarget = isTarget;

        ctx.save();
        roundRect(ctx, x + pad, y + pad, sz, sz, 7);
        ctx.fillStyle = onTarget ? "#16a34a" : "#d97706";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = onTarget ? "#86efac" : "#fcd34d";
        ctx.stroke();

        // Crate cross detail
        ctx.beginPath();
        ctx.moveTo(x + pad + 5, y + pad + 5);
        ctx.lineTo(x + pad + sz - 5, y + pad + sz - 5);
        ctx.moveTo(x + pad + sz - 5, y + pad + 5);
        ctx.lineTo(x + pad + 5, y + pad + sz - 5);
        ctx.strokeStyle = onTarget ? "rgba(255,255,255,0.45)" : "rgba(69,26,3,0.45)";
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  // Draw fruit-fly player sprite
  drawFruitFly(ctx, state.player.col * tile, state.player.row * tile, tile, state.facing);
}

function drawFruitFly(ctx, x, y, tile, facing) {
  const cx = x + tile / 2;
  const cy = y + tile / 2;
  const r = tile * 0.3;

  ctx.save();
  ctx.translate(cx, cy);
  const angles = { UP: -Math.PI / 2, DOWN: Math.PI / 2, LEFT: Math.PI, RIGHT: 0 };
  ctx.rotate(angles[facing] ?? 0);

  // Translucent wings
  ctx.fillStyle = "rgba(186, 230, 253, 0.55)";
  ctx.beginPath();
  ctx.ellipse(-r * 0.35, -r * 0.72, r * 0.65, r * 0.32, -0.45, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.ellipse(-r * 0.35, r * 0.72, r * 0.65, r * 0.32, 0.45, 0, Math.PI * 2);
  ctx.fill();

  // Body (golden-amber fruit fly thorax/abdomen)
  ctx.fillStyle = "#f59e0b";
  ctx.beginPath();
  ctx.ellipse(-r * 0.1, 0, r * 0.82, r * 0.52, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#fef3c7";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Compound red eyes
  ctx.fillStyle = "#ef4444";
  ctx.beginPath();
  ctx.arc(r * 0.55, -r * 0.25, r * 0.24, 0, Math.PI * 2);
  ctx.arc(r * 0.55, r * 0.25, r * 0.24, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function resetBrainDisplay() {
  for (const dir of ["UP", "DOWN", "LEFT", "RIGHT"]) {
    $(`prob-${dir}`).style.width = "0%";
    $(`prob-val-${dir}`).textContent = "0%";
  }
  $("brain-action").textContent = "—";
  $("brain-value").textContent = "—";
  $("brain-spikes").textContent = "—";
  $("inference-ms").textContent = "— ms";
}

function updateBrainDisplay(data) {
  if (data.probs) {
    for (const dir of ["UP", "DOWN", "LEFT", "RIGHT"]) {
      const pct = Math.round((data.probs[dir] || 0) * 100);
      $(`prob-${dir}`).style.width = `${pct}%`;
      $(`prob-val-${dir}`).textContent = `${pct}%`;
    }
  }
  $("brain-action").textContent = data.action || "—";
  $("brain-value").textContent = typeof data.value === "number" ? data.value.toFixed(2) : "—";
  if (typeof data.active_neurons === "number" && data.feature_dim) {
    $("brain-spikes").textContent = `${data.active_neurons}/${data.feature_dim}`;
  }
  $("inference-ms").textContent = `${data.inference_ms ?? 0} ms`;
}

async function queryAgentStep(applyMove = true) {
  if (state.agentBusy) return null;
  state.agentBusy = true;
  try {
    const res = await fetch("/api/agent/step", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        level: state.currentLevelName,
        mode: state.networkMode,
        state: { player: state.player, boxes: state.boxes },
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Gagal menjalankan inferensi agen");
    }
    updateBrainDisplay(data);

    if (applyMove && data.next_state) {
      const prevBoxes = state.boxes;
      const nextBoxes = data.next_state.boxes || [];
      const pushed = prevBoxes.some((b, i) => !nextBoxes[i] || b.row !== nextBoxes[i].row || b.col !== nextBoxes[i].col);

      state.player = data.next_state.player;
      state.boxes = nextBoxes;
      if (data.action) state.facing = data.action;
      state.steps += 1;
      if (pushed) state.pushes += 1;
      state.won = Boolean(data.won);
      state.deadlocked = Boolean(data.deadlocked);
      updateStats();
      drawBoard();

      if (state.won) {
        stopAgentLoop();
        showOverlay("🤖", `Agen Menang di ${state.currentLevelName}!`, `Diselesaikan dalam ${state.steps} langkah (${state.networkMode}).`);
      } else if (state.deadlocked || !data.action) {
        stopAgentLoop();
        showOverlay("⚠️", "Agen Terjebak (Deadlock)", `Terhenti setelah ${state.steps} langkah. Coba latih ulang atau ganti level.`);
      }
    }
    return data;
  } catch (err) {
    stopAgentLoop();
    showToast(err.message, 4000);
    return null;
  } finally {
    state.agentBusy = false;
  }
}

function startAgentLoop() {
  if (state.won || state.deadlocked) {
    loadLevel(state.currentLevelName);
  }
  state.agentRunning = true;
  $("btn-agent-play").textContent = "⏸ Jeda";
  updateStats();

  const tick = async () => {
    if (!state.agentRunning) return;
    const data = await queryAgentStep(true);
    if (!state.agentRunning || !data || state.won || state.deadlocked) return;
    if (state.steps >= 120) {
      stopAgentLoop();
      showOverlay("⏱️", "Batas Langkah Demo", "Agen mencapai 120 langkah pada tampilan demo ini.");
      return;
    }
    state.agentTimer = setTimeout(tick, state.speedMs);
  };
  tick();
}

function stopAgentLoop() {
  state.agentRunning = false;
  clearTimeout(state.agentTimer);
  state.agentTimer = null;
  $("btn-agent-play").textContent = "▶ Mulai";
  if (currentLevel()) updateStats();
}

function setPlayMode(mode) {
  stopAgentLoop();
  state.playMode = mode;
  const isManual = mode === "manual";
  $("tab-manual").classList.toggle("active", isManual);
  $("tab-agent").classList.toggle("active", !isManual);
  $("manual-controls").classList.toggle("hidden", !isManual);
  $("agent-controls").classList.toggle("hidden", isManual);
  loadLevel(state.currentLevelName);
}

function updateCheckpointBadge() {
  const info = state.checkpoints[state.networkMode];
  const el = $("checkpoint-badge");
  if (info && info.available) {
    el.className = "badge badge-ok";
    el.textContent = `Checkpoint siap (${info.dimension}D)`;
  } else {
    el.className = "badge badge-warn";
    el.textContent = `Belum ada checkpoint ${state.networkMode}`;
  }
}

function renderEvalIndicators(data) {
  const sr = data.success_rate;
  if (sr) {
    $("ind-success").textContent = `${sr.rate_pct.toFixed(1)}%`;
    $("ind-success-sub").textContent = `${sr.solved_levels}/${sr.total_levels} level selesai`;
  }

  const eff = data.step_efficiency;
  if (eff) {
    if (eff.solved_levels > 0) {
      $("ind-efficiency").textContent = `${eff.avg_steps_solved.toFixed(1)} langkah`;
      $("ind-efficiency-sub").textContent = `min ${eff.min_steps_solved} · maks ${eff.max_steps_solved} (all: ${eff.avg_steps_all.toFixed(1)})`;
    } else {
      $("ind-efficiency").textContent = "—";
      $("ind-efficiency-sub").textContent = `belum ada level selesai (all: ${eff.avg_steps_all.toFixed(1)})`;
    }
  }

  const conv = data.convergence;
  if (conv && conv.available) {
    $("ind-convergence").textContent = conv.converged ? `Episode ${conv.episodes_to_converge}` : "Belum stabil";
    $("ind-convergence-sub").textContent = conv.status || `window ${conv.window_size} · akhir ${conv.final_window_success_pct.toFixed(1)}%`;
  } else {
    $("ind-convergence").textContent = "—";
    $("ind-convergence-sub").textContent = "butuh data training.json";
  }

  const te = data.training_effectiveness;
  if (te && te.available) {
    const sign = te.delta_success_pct >= 0 ? "+" : "";
    $("ind-effectiveness").textContent = `${sign}${te.delta_success_pct.toFixed(1)}%`;
    $("ind-effectiveness-sub").textContent = `awal ${te.initial_success_pct.toFixed(1)}% → akhir ${te.final_success_pct.toFixed(1)}% (ΔR ${te.delta_avg_reward >= 0 ? "+" : ""}${te.delta_avg_reward.toFixed(1)})`;
  } else {
    $("ind-effectiveness").textContent = "—";
    $("ind-effectiveness-sub").textContent = "butuh data training.json";
  }

  const gen = data.generalization;
  if (gen && gen.available) {
    $("ind-generalization").textContent = `${gen.unseen_success_rate_pct.toFixed(1)}% (${gen.unseen_solved}/${gen.unseen_total} unseen)`;
    $("ind-generalization-sub").textContent = `seen: ${gen.seen_success_rate_pct.toFixed(1)}% (${gen.seen_solved}/${gen.seen_total}) · gap: ${gen.generalization_gap_pct.toFixed(1)}%`;
  } else if (gen) {
    $("ind-generalization").textContent = "Belum ada split unseen";
    $("ind-generalization-sub").textContent = gen.note || "Latih pada subset level (mis. Default Config 6 level), lalu eval semua 12 level";
  }
}

async function runEvalAll() {
  const btn = $("btn-eval-all");
  btn.disabled = true;
  btn.textContent = "Menguji...";
  try {
    const maxSteps = parseInt($("train-max-steps").value, 10) || 80;
    const res = await fetch("/api/eval", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ levels: "all", mode: state.networkMode, max_steps: maxSteps }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Eval gagal");

    state.evalResults = {};
    const tbody = $("eval-tbody");
    tbody.innerHTML = "";
    for (const r of data.results || []) {
      state.evalResults[r.level] = r;
      const splitTag =
        r.seen_in_training === true
          ? '<span class="split-seen">Train</span>'
          : r.seen_in_training === false
            ? '<span class="split-unseen">Unseen</span>'
            : '<span class="muted">—</span>';
      const statusText = r.success ? "LULUS" : r.deadlock ? "DEADLOCK" : "TIMEOUT";
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${r.level}</strong></td>
        <td>${splitTag}</td>
        <td class="${r.success ? "tag-pass" : "tag-fail"}">${statusText}</td>
        <td>${r.steps}</td>
        <td>${r.reward}</td>
      `;
      tr.addEventListener("click", () => {
        setPlayMode("agent");
        loadLevel(r.level);
      });
      tbody.appendChild(tr);
    }

    renderEvalIndicators(data);
    $("eval-summary").innerHTML = `Selesai: <strong>${data.solved}/${data.total}</strong> level lulus · rata-rata reward <strong>${data.avg_reward.toFixed(1)}</strong> · inferensi <strong>${data.total_inference_ms ?? 0} ms</strong>`;
    renderLevelList();
    showToast(`Eval selesai: ${data.solved}/${data.total} level lulus!`);
  } catch (err) {
    showToast(err.message, 4000);
  } finally {
    btn.disabled = false;
    btn.textContent = "Jalankan Eval";
  }
}

async function runTraining() {
  const btn = $("btn-train");
  btn.disabled = true;
  $("train-status").textContent = "Training...";
  try {
    let levelsVal = $("train-levels").value;
    if (levelsVal === "current") levelsVal = state.currentLevelName;

    const payload = {
      levels: levelsVal,
      mode: state.networkMode,
      episodes: parseInt($("train-episodes").value, 10) || 300,
      max_steps: parseInt($("train-max-steps").value, 10) || 80,
      learning_rate: parseFloat($("train-lr").value) || 0.01,
    };
    const res = await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Training gagal");

    state.checkpoints[state.networkMode] = {
      available: true,
      path: data.checkpoint,
      dimension: state.networkMode === "connectome" ? 1024 : 64,
    };
    updateCheckpointBadge();
    drawTrainingChart(data.metrics || []);
    $("train-status").textContent = `${data.success_count}/${data.episodes} win (${(data.duration_ms / 1000).toFixed(1)}s)`;
    showToast(`Training selesai (${data.episodes} episode). Checkpoint diperbarui!`);
    await runEvalAll();
  } catch (err) {
    $("train-status").textContent = "Error";
    showToast(err.message, 4500);
  } finally {
    btn.disabled = false;
  }
}

async function loadTrainingMetrics() {
  try {
    const res = await fetch(`/api/training-metrics?mode=${encodeURIComponent(state.networkMode)}`);
    if (!res.ok) return;
    const data = await res.json();
    drawTrainingChart(data.metrics || []);
  } catch {
    // ignore
  }
}

function drawTrainingChart(metrics) {
  const canvas = $("training-chart");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (!metrics || metrics.length === 0) {
    $("chart-meta").textContent = "Belum ada data";
    ctx.fillStyle = "#64748b";
    ctx.font = "12px sans-serif";
    ctx.fillText("Belum ada riwayat training untuk mode ini.", 14, h / 2);
    return;
  }

  // Rolling window average for readability
  const win = Math.max(1, Math.floor(metrics.length / 40));
  const series = [];
  for (let i = 0; i < metrics.length; i++) {
    const start = Math.max(0, i - win + 1);
    let sum = 0;
    for (let j = start; j <= i; j++) sum += metrics[j].reward;
    series.push(sum / (i - start + 1));
  }

  const minR = Math.min(...series, -20);
  const maxR = Math.max(...series, 100);
  const pad = 12;

  // Zero line
  const zeroY = h - pad - ((0 - minR) / (maxR - minR || 1)) * (h - pad * 2);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad, zeroY);
  ctx.lineTo(w - pad, zeroY);
  ctx.stroke();
  ctx.setLineDash([]);

  // Reward curve
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2;
  ctx.beginPath();
  series.forEach((val, idx) => {
    const x = pad + (idx / Math.max(1, series.length - 1)) * (w - pad * 2);
    const y = h - pad - ((val - minR) / (maxR - minR || 1)) * (h - pad * 2);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  const wins = metrics.filter((m) => m.success).length;
  $("chart-meta").textContent = `${metrics.length} ep · ${Math.round((wins / metrics.length) * 100)}% win`;
}

function stepLevel(delta) {
  const idx = state.levels.findIndex((l) => l.name === state.currentLevelName);
  if (idx < 0) return;
  const next = (idx + delta + state.levels.length) % state.levels.length;
  loadLevel(state.levels[next].name);
}

async function init() {
  const res = await fetch("/api/levels");
  const data = await res.json();
  state.levels = data.levels || [];
  state.checkpoints = data.checkpoints || {};
  state.hasConnectome = Boolean(data.has_connectome);

  // Prefer lightweight if its checkpoint is ready so interactive demo is snappy
  if (state.checkpoints.lightweight?.available) {
    state.networkMode = "lightweight";
  } else {
    state.networkMode = data.default_mode || "lightweight";
  }

  for (const lvl of state.levels) {
    lvl._wallSet = buildLookup(lvl.walls);
    lvl._targetSet = buildLookup(lvl.targets);
    state.levelMap[lvl.name] = lvl;
  }

  const modeSelect = $("network-mode");
  modeSelect.value = state.networkMode;
  if (!state.hasConnectome) {
    modeSelect.querySelector('option[value="connectome"]').disabled = true;
  }
  updateCheckpointBadge();

  modeSelect.addEventListener("change", () => {
    stopAgentLoop();
    state.networkMode = modeSelect.value;
    $("train-lr").value = state.networkMode === "connectome" ? "0.0005" : "0.01";
    $("train-episodes").value = state.networkMode === "connectome" ? "50" : "600";
    updateCheckpointBadge();
    loadTrainingMetrics();
  });

  $("tab-manual").addEventListener("click", () => setPlayMode("manual"));
  $("tab-agent").addEventListener("click", () => setPlayMode("agent"));

  document.querySelectorAll(".dpad-btn").forEach((btn) => {
    btn.addEventListener("click", () => moveManual(btn.dataset.dir));
  });
  $("btn-undo").addEventListener("click", undoManual);
  $("btn-reset").addEventListener("click", () => loadLevel(state.currentLevelName));
  $("btn-hint").addEventListener("click", async () => {
    const data = await queryAgentStep(false);
    if (data?.action) {
      showToast(`Saran agen RL (${state.networkMode}): ${data.action}`);
    }
  });

  $("btn-agent-play").addEventListener("click", () => {
    if (state.agentRunning) stopAgentLoop();
    else startAgentLoop();
  });
  $("btn-agent-step").addEventListener("click", () => {
    if (!state.won && !state.deadlocked) queryAgentStep(true);
  });
  $("btn-agent-reset").addEventListener("click", () => loadLevel(state.currentLevelName));

  $("speed-slider").addEventListener("input", (e) => {
    state.speedMs = parseInt(e.target.value, 10);
    $("speed-label").textContent = `${state.speedMs}ms`;
  });

  $("overlay-retry").addEventListener("click", () => loadLevel(state.currentLevelName));
  $("overlay-next").addEventListener("click", () => stepLevel(1));

  $("btn-eval-all").addEventListener("click", runEvalAll);
  $("btn-train").addEventListener("click", runTraining);

  window.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    const keyMap = {
      ArrowUp: "UP",
      KeyW: "UP",
      ArrowDown: "DOWN",
      KeyS: "DOWN",
      ArrowLeft: "LEFT",
      KeyA: "LEFT",
      ArrowRight: "RIGHT",
      KeyD: "RIGHT",
    };
    if (keyMap[e.code]) {
      e.preventDefault();
      moveManual(keyMap[e.code]);
    } else if (e.code === "KeyZ" || e.code === "Backspace") {
      e.preventDefault();
      undoManual();
    } else if (e.code === "KeyR") {
      e.preventDefault();
      loadLevel(state.currentLevelName);
    } else if (e.key === "[") {
      stepLevel(-1);
    } else if (e.key === "]") {
      stepLevel(1);
    }
  });

  loadLevel(state.levels[0]?.name || "level01");
  await loadTrainingMetrics();
  if (state.checkpoints[state.networkMode]?.available) {
    runEvalAll();
  }
}

init();
