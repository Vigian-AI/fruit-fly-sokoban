(() => {
  "use strict";

  const DIRS = {
    UP: [-1, 0],
    DOWN: [1, 0],
    LEFT: [0, -1],
    RIGHT: [0, 1],
  };

  const DIR_ARROW = {
    UP: "↑",
    DOWN: "↓",
    LEFT: "←",
    RIGHT: "→",
  };

  const FLY_SVG = `
    <svg class="fly-sprite" viewBox="0 0 36 36" aria-hidden="true">
      <ellipse cx="13" cy="14" rx="7.5" ry="4" transform="rotate(-28 13 14)" fill="#7dd3fc" opacity="0.8"/>
      <ellipse cx="23" cy="14" rx="7.5" ry="4" transform="rotate(28 23 14)" fill="#7dd3fc" opacity="0.8"/>
      <ellipse cx="18" cy="21.5" rx="5.8" ry="7.8" fill="#f59e0b" stroke="#78350f" stroke-width="1"/>
      <line x1="13" y1="20" x2="23" y2="20" stroke="#78350f" stroke-width="1.3"/>
      <line x1="13" y1="23.5" x2="23" y2="23.5" stroke="#78350f" stroke-width="1.3"/>
      <circle cx="18" cy="12" r="4.4" fill="#d97706" stroke="#78350f" stroke-width="0.9"/>
      <circle cx="16.1" cy="11.2" r="1.7" fill="#ef4444"/>
      <circle cx="19.9" cy="11.2" r="1.7" fill="#ef4444"/>
      <circle cx="15.6" cy="10.7" r="0.5" fill="#fff"/>
      <circle cx="19.4" cy="10.7" r="0.5" fill="#fff"/>
    </svg>`;

  const PIPELINE_STAGES = {
    state: {
      title: "1. State Sokoban → 4 Channel Biner",
      desc: "Papan Sokoban tidak diberikan sebagai teks atau gambar kepada jaringan. Setiap sel papan dipecah menjadi 4 channel biner terpisah berukuran Tinggi × Lebar: (1) Dinding, (2) Target, (3) Box, dan (4) Pemain. Dengan cara ini, saat box berada di atas target (*), baik channel target maupun channel box aktif bersamaan.",
      formula: "input = [Wall(H×W), Target(H×W), Box(H×W), Player(H×W)]",
      extra: "Ukuran papan dibaca secara dinamis mengikuti level yang dipilih (level01 s.d. level12).",
    },
    retina: {
      title: "2. Retina Encoder (Fotoreseptor)",
      desc: "Representasi 4 channel diteruskan ke retina encoder. Pada mode connectome (FlyEM MaleCNS v1.0), channel dinding+target merangsang pool sensor pertama (R1–R6/R8), sedangkan channel box+pemain merangsang pool sensor kedua dengan arus input sebesar 0.5.",
      formula: "stimulus_current = 0.5  jika sel aktif pada channel terkait",
      extra: "Pada mode lightweight, seluruh 4 channel diproyeksikan langsung ke jaringan LIF acak ber-seed tetap.",
    },
    network: {
      title: "3. Frozen Spiking Network (LIF / FlyEM MaleCNS)",
      desc: "Arus sensor disimulasikan melintasi jaringan neuron spiking Leaky Integrate-and-Fire (LIF). Seluruh bobot jaringan ini BEKU (frozen) selama training—artinya ia bekerja sebagai penyaring fitur biologis tetap yang mengubah state papan menjadi vektor aktivitas neuron x.",
      formula: "lightweight: 64 neuron LIF (8 ticks)  |  connectome: 164.606 neuron MaleCNS (48 ticks, 1.024 readout)",
      extra: "Menggunakan seed yang sama menjamin jaringan lightweight menghasilkan vektor fitur yang konsisten dan dapat direproduksi.",
    },
    policy: {
      title: "4. Masked Linear Policy (z = Wx + b)",
      desc: "Vektor aktivitas x masuk ke kepala policy linear yang menghitung 4 logit—satu untuk setiap arah (UP, DOWN, LEFT, RIGHT). Aksi yang menabrak dinding atau tidak bisa mendorong box dimask (dibuang), lalu sisa aksi legal diubah menjadi probabilitas melalui softmax yang stabil secara numerik.",
      formula: "z_a = Σ(W_{a,i} · x_i) + b_a   →   π(a|s) = softmax(masked(z))",
      extra: "Saat training: aksi diambil secara stochastic (eksplorasi). Saat bermain/evaluasi: aksi legal dengan probabilitas terbesar dipilih (greedy).",
    },
    reinforce: {
      title: "5. Pembaruan On-Policy REINFORCE + Baseline",
      desc: "Setelah satu episode berakhir, sistem menghitung Return terdiskon G_t dari belakang ke depan (gamma default 0.99), lalu menghitung Advantage A_t = G_t - V(s_t). Jika A_t > 0, aksi tersebut lebih baik dari perkiraan sehingga probabilitasnya dinaikkan. Jika A_t < 0, probabilitasnya diturunkan. Head value V(s) juga diperbarui agar tebakan makin akurat.",
      formula: "A_t = G_t - V(s_t)   |   ∇J ≈ A_t · ∇ log π(a_t | s_t)   |   G_t = r_t + γ · G_{t+1}",
      extra: "Parameter yang diperbarui hanya bobot policy (W, b) dan value baseline (ValueWeights, ValueBias)—sekali per episode.",
    },
  };

  let levels = [];
  let levelMap = {};
  let serverStatus = null;

  // Manual play state
  let playState = null;

  // Model play state
  let modelState = null;
  let modelTimer = null;
  let modelRunning = false;

  // Training lab state
  let trainES = null;
  let trainMetrics = [];

  const $ = (id) => document.getElementById(id);

  function posKey(r, c) { return `${r},${c}`; }

  function cloneState(s) {
    return {
      player: [s.player[0], s.player[1]],
      boxes: s.boxes.map((b) => [b[0], b[1]]),
    };
  }

  function makeSets(board) {
    const walls = new Set(board.walls.map(([r, c]) => posKey(r, c)));
    const targets = new Set(board.targets.map(([r, c]) => posKey(r, c)));
    return { walls, targets };
  }

  function boxIndexAt(state, r, c) {
    return state.boxes.findIndex(([br, bc]) => br === r && bc === c);
  }

  function isLegal(board, state, dir) {
    const [dr, dc] = DIRS[dir];
    const { walls } = makeSets(board);
    const nr = state.player[0] + dr;
    const nc = state.player[1] + dc;
    if (walls.has(posKey(nr, nc))) return false;
    const bi = boxIndexAt(state, nr, nc);
    if (bi < 0) return true;
    const br = nr + dr;
    const bc = nc + dc;
    return !walls.has(posKey(br, bc)) && boxIndexAt(state, br, bc) < 0;
  }

  function stepBoard(board, state, dir) {
    if (!isLegal(board, state, dir)) {
      return { state, moved: false };
    }
    const [dr, dc] = DIRS[dir];
    const next = cloneState(state);
    const nr = state.player[0] + dr;
    const nc = state.player[1] + dc;
    next.player = [nr, nc];
    const bi = boxIndexAt(next, nr, nc);
    if (bi >= 0) {
      next.boxes[bi] = [nr + dr, nc + dc];
    }
    return { state: next, moved: true };
  }

  function isWon(board, state) {
    const { targets } = makeSets(board);
    return state.boxes.length > 0 && state.boxes.every(([r, c]) => targets.has(posKey(r, c)));
  }

  function countBoxesOnTarget(board, state) {
    const { targets } = makeSets(board);
    return state.boxes.filter(([r, c]) => targets.has(posKey(r, c))).length;
  }

  function isDeadlocked(board, state) {
    const { walls, targets } = makeSets(board);
    for (const [r, c] of state.boxes) {
      if (targets.has(posKey(r, c))) continue;
      const v = walls.has(posKey(r - 1, c)) || walls.has(posKey(r + 1, c));
      const h = walls.has(posKey(r, c - 1)) || walls.has(posKey(r, c + 1));
      if (v && h) return true;
    }
    return false;
  }

  function renderBoard(el, board, state) {
    const { walls, targets } = makeSets(board);
    const boxSet = new Set(state.boxes.map(([r, c]) => posKey(r, c)));
    const tileSize = Math.max(30, Math.min(54, Math.floor(420 / Math.max(board.width, board.height))));
    el.style.setProperty("--tile-size", `${tileSize}px`);
    el.style.gridTemplateColumns = `repeat(${board.width}, ${tileSize}px)`;
    el.innerHTML = "";

    for (let r = 0; r < board.height; r++) {
      for (let c = 0; c < board.width; c++) {
        const key = posKey(r, c);
        const tile = document.createElement("div");
        const isWall = walls.has(key);
        const isTarget = targets.has(key);
        const hasBox = boxSet.has(key);
        const isPlayer = state.player[0] === r && state.player[1] === c;

        tile.className = "tile " + (isWall ? "tile-wall" : isTarget ? "tile-target" : "tile-floor");
        if (hasBox) {
          const box = document.createElement("div");
          box.className = "box-sprite" + (isTarget ? " box-on-target" : "");
          tile.appendChild(box);
        } else if (isPlayer) {
          tile.innerHTML = FLY_SVG;
        }
        el.appendChild(tile);
      }
    }
  }

  function renderChannels(el, board, state) {
    const { walls, targets } = makeSets(board);
    const boxSet = new Set(state.boxes.map(([r, c]) => posKey(r, c)));
    const specs = [
      { label: "Wall (#)", cls: "ch-wall", fn: (r, c) => walls.has(posKey(r, c)) },
      { label: "Target (.)", cls: "ch-target", fn: (r, c) => targets.has(posKey(r, c)) },
      { label: "Box ($/*)", cls: "ch-box", fn: (r, c) => boxSet.has(posKey(r, c)) },
      { label: "Player (@/+)", cls: "ch-player", fn: (r, c) => state.player[0] === r && state.player[1] === c },
    ];
    el.innerHTML = "";
    for (const sp of specs) {
      const card = document.createElement("div");
      card.className = "channel-card";
      card.innerHTML = `<div class="channel-name">${sp.label}</div>`;
      const grid = document.createElement("div");
      grid.className = "channel-matrix";
      grid.style.gridTemplateColumns = `repeat(${board.width}, 1fr)`;
      for (let r = 0; r < board.height; r++) {
        for (let c = 0; c < board.width; c++) {
          const cell = document.createElement("div");
          cell.className = `ch-cell ${sp.cls}` + (sp.fn(r, c) ? " on" : "");
          grid.appendChild(cell);
        }
      }
      card.appendChild(grid);
      el.appendChild(card);
    }
  }

  // ==================== API & STATUS ====================
  async function fetchStatus() {
    const res = await fetch("/api/status");
    serverStatus = await res.json();
    $("pill-mode").textContent = `Mode: ${serverStatus.network_mode} (${serverStatus.feature_dimension}d)`;
    const pPolicy = $("pill-policy");
    if (serverStatus.policy_trained) {
      pPolicy.textContent = "Policy: Siap (Terlatih)";
      pPolicy.className = "pill pill-ok";
    } else {
      pPolicy.textContent = "Policy: Belum dilatih";
      pPolicy.className = "pill pill-warn";
    }
    $("model-source-info").textContent = serverStatus.policy_source;
    const netSel = $("model-network");
    const trNetSel = $("train-network");
    const connOptModel = netSel.querySelector('option[value="connectome"]');
    const connOptTrain = trNetSel.querySelector('option[value="connectome"]');
    if (!serverStatus.connectome_available) {
      if (connOptModel) connOptModel.textContent = "connectome (belum tersedia di data/connectome)";
      if (connOptTrain) connOptTrain.textContent = "connectome (belum tersedia)";
    } else if (serverStatus.connectome_meta) {
      const n = serverStatus.connectome_meta.neurons.toLocaleString("id-ID");
      if (connOptModel) connOptModel.textContent = `connectome (MaleCNS ${n} neuron)`;
      if (connOptTrain) connOptTrain.textContent = `connectome (MaleCNS ${n} neuron)`;
    }
  }

  async function fetchLevels() {
    const res = await fetch("/api/levels");
    const data = await res.json();
    levels = data.levels || [];
    levelMap = {};
    for (const l of levels) levelMap[l.name] = l;

    const selects = [$("play-level"), $("model-level"), $("train-level")];
    for (const sel of selects) {
      sel.innerHTML = "";
      for (const l of levels) {
        const opt = document.createElement("option");
        opt.value = l.name;
        opt.textContent = `${l.name} (${l.width}×${l.height}, ${l.boxes} box)`;
        sel.appendChild(opt);
      }
      if (sel.id === "train-level") {
        const allOpt = document.createElement("option");
        allOpt.value = "all";
        allOpt.textContent = "all (semua 12 level)";
        sel.appendChild(allOpt);
      }
    }
    await refreshSavedCheckpointBadges();
  }

  async function refreshSavedCheckpointBadges() {
    try {
      const mode = $("model-network").value || "lightweight";
      const res = await fetch(`/api/checkpoints?network_mode=${encodeURIComponent(mode)}`);
      const data = await res.json();
      const saved = new Set((data.checkpoints || []).map((c) => c.level));
      const modelSel = $("model-level");
      for (const opt of modelSel.options) {
        const l = levelMap[opt.value];
        if (!l) continue;
        opt.textContent = `${l.name} (${l.width}×${l.height}, ${l.boxes} box)${saved.has(l.name) ? " ✓" : ""}`;
      }
    } catch (_) {}
  }

  // ==================== TABS ====================
  function switchTab(name) {
    document.querySelectorAll(".tab").forEach((b) => {
      const active = b.dataset.tab === name;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${name}`);
    });
    if (name === "model") {
      fetchStatus().then(() => refreshSavedCheckpointBadges()).then(() => refreshModelPrediction());
    }
  }

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  $("btn-go-train").addEventListener("click", () => switchTab("learn"));

  // ==================== TAB 1: MANUAL PLAY ====================
  function initPlay(levelName) {
    const info = levelMap[levelName];
    if (!info) return;
    playState = {
      level: levelName,
      board: info.board,
      current: { player: [...info.board.player], boxes: info.board.boxes.map((b) => [...b]) },
      history: [],
      moves: [],
      steps: 0,
      reward: 0,
      ended: false,
      won: false,
      deadlocked: false,
    };
    updatePlayUI();
  }

  function movePlay(dir) {
    if (!playState || playState.ended) return;
    if (!isLegal(playState.board, playState.current, dir)) return;
    playState.history.push({
      state: cloneState(playState.current),
      steps: playState.steps,
      reward: playState.reward,
    });
    const res = stepBoard(playState.board, playState.current, dir);
    playState.current = res.state;
    playState.steps += 1;
    playState.reward += res.moved ? -1 : -2;
    playState.moves.push(dir);
    if (isWon(playState.board, playState.current)) {
      playState.reward += 100;
      playState.won = true;
      playState.ended = true;
    } else if (isDeadlocked(playState.board, playState.current)) {
      playState.reward -= 10;
      playState.deadlocked = true;
      playState.ended = true;
    }
    updatePlayUI();
  }

  function undoPlay() {
    if (!playState || playState.history.length === 0) return;
    const prev = playState.history.pop();
    playState.current = prev.state;
    playState.steps = prev.steps;
    playState.reward = prev.reward;
    playState.moves.pop();
    playState.ended = false;
    playState.won = false;
    playState.deadlocked = false;
    updatePlayUI();
  }

  function updatePlayUI() {
    renderBoard($("play-board"), playState.board, playState.current);
    renderChannels($("play-channels"), playState.board, playState.current);
    $("play-steps").textContent = playState.steps;
    $("play-reward").textContent = playState.reward;
    const onT = countBoxesOnTarget(playState.board, playState.current);
    $("play-boxes").textContent = `${onT}/${playState.board.boxes.length}`;

    const badge = $("play-status");
    const banner = $("play-banner");
    if (playState.won) {
      badge.textContent = "Menang!";
      badge.className = "stat-badge badge-win";
      banner.textContent = `Selamat! Level ${playState.level} selesai dalam ${playState.steps} langkah dengan total reward ${playState.reward}.`;
      banner.className = "banner banner-win";
    } else if (playState.deadlocked) {
      badge.textContent = "Deadlock";
      badge.className = "stat-badge badge-dead";
      banner.textContent = "Box terjebak di sudut (deadlock, penalti -10). Tekan Undo atau Reset.";
      banner.className = "banner banner-dead";
    } else {
      badge.textContent = "Bermain";
      badge.className = "stat-badge badge-neutral";
      banner.className = "banner hidden";
    }

    const hist = $("play-history");
    if (playState.moves.length === 0) {
      hist.innerHTML = `<span class="muted small">Belum ada langkah.</span>`;
    } else {
      hist.innerHTML = playState.moves
        .slice(-40)
        .map((m) => `<span class="hist-pill" title="${m}">${DIR_ARROW[m]}</span>`)
        .join("");
    }
  }

  $("play-level").addEventListener("change", (e) => initPlay(e.target.value));
  $("play-reset").addEventListener("click", () => initPlay($("play-level").value));
  $("play-undo").addEventListener("click", undoPlay);
  $("btn-gen-level").addEventListener("click", async () => {
    const statusEl = $("gen-status");
    const btn = $("btn-gen-level");
    btn.disabled = true;
    statusEl.textContent = "Membuat & mengecek solvability...";
    try {
      const res = await fetch("/api/levels/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          width: Number($("gen-width").value) || 8,
          height: Number($("gen-height").value) || 6,
          boxes: Number($("gen-boxes").value) || 1,
          walls: Number($("gen-walls").value) || 5,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        statusEl.textContent = data.error || "Gagal membuat level.";
        return;
      }
      await fetchLevels();
      $("play-level").value = data.name;
      $("model-level").value = data.name;
      $("train-level").value = data.name;
      initPlay(data.name);
      initModel(data.name);
      statusEl.textContent = `${data.name} dibuat (min ${data.min_steps} langkah, solvable ✓)`;
    } catch (err) {
      statusEl.textContent = "Error: " + err.message;
    } finally {
      btn.disabled = false;
    }
  });
  document.querySelectorAll(".dpad-btn").forEach((btn) => {
    btn.addEventListener("click", () => movePlay(btn.dataset.dir));
  });

  window.addEventListener("keydown", (e) => {
    const playTabActive = $("tab-play").classList.contains("active");
    if (!playTabActive) return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    const keyMap = {
      ArrowUp: "UP", w: "UP", W: "UP",
      ArrowDown: "DOWN", s: "DOWN", S: "DOWN",
      ArrowLeft: "LEFT", a: "LEFT", A: "LEFT",
      ArrowRight: "RIGHT", d: "RIGHT", D: "RIGHT",
    };
    if (keyMap[e.key]) {
      e.preventDefault();
      movePlay(keyMap[e.key]);
    } else if (e.key === "r" || e.key === "R") {
      initPlay($("play-level").value);
    } else if (e.key === "z" || e.key === "Z") {
      undoPlay();
    }
  });

  // ==================== TAB 2: MODEL PLAY ====================
  function stopModelLoop() {
    modelRunning = false;
    if (modelTimer) {
      clearTimeout(modelTimer);
      modelTimer = null;
    }
    $("model-play").textContent = "▶ Jalankan";
  }

  function initModel(levelName) {
    stopModelLoop();
    const info = levelMap[levelName];
    if (!info) return;
    modelState = {
      level: levelName,
      board: info.board,
      current: { player: [...info.board.player], boxes: info.board.boxes.map((b) => [...b]) },
      steps: 0,
      reward: 0,
      maxSteps: 60,
      ended: false,
      lastPred: null,
    };
    updateModelBoardUI("Siap", "badge-neutral");
    refreshModelPrediction();
  }

  function updateModelBoardUI(statusText, statusClass) {
    renderBoard($("model-board"), modelState.board, modelState.current);
    $("model-steps").textContent = modelState.steps;
    $("model-reward").textContent = modelState.reward;
    const badge = $("model-status");
    badge.textContent = statusText;
    badge.className = `stat-badge ${statusClass}`;
  }

  async function refreshModelPrediction() {
    if (!modelState) return null;
    const mode = $("model-network").value;
    const neurons = Number($("model-neurons").value) || 256;
    try {
      const res = await fetch("/api/model/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          level: modelState.level,
          player: modelState.current.player,
          boxes: modelState.current.boxes,
          network_mode: mode,
          neurons: neurons,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        $("model-banner").textContent = data.error || "Gagal memprediksi aksi.";
        $("model-banner").className = "banner banner-dead";
        return null;
      }
      modelState.lastPred = data;
      $("model-value").textContent = Number(data.value || 0).toFixed(2);
      $("model-feat-dim").textContent = `(${data.feature_dim} dimensi)`;
      $("model-source-info").textContent = data.policy_source;
      renderProbBars(data.probs, data.legal || [], data.chosen_action);
      renderSpikeGrid(data.features_sample || []);
      return data;
    } catch (err) {
      $("model-banner").textContent = "Koneksi ke server gagal: " + err.message;
      $("model-banner").className = "banner banner-dead";
      return null;
    }
  }

  function renderProbBars(probs, legal, chosen) {
    const el = $("model-probs");
    el.innerHTML = "";
    const legalSet = new Set(legal);
    for (const dir of ["UP", "DOWN", "LEFT", "RIGHT"]) {
      const isOk = legalSet.has(dir);
      const p = isOk ? (probs[dir] || 0) : 0;
      const pct = (p * 100).toFixed(1);
      const isBest = isOk && dir === chosen;
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <div class="prob-head">
          <span>${DIR_ARROW[dir]} ${dir}${isBest ? " ★" : ""}</span>
          <span>${isOk ? pct + "%" : "Masked (Ilegal)"}</span>
        </div>
        <div class="prob-track">
          <div class="prob-fill ${!isOk ? "illegal" : isBest ? "best" : ""}" style="width: ${pct}%"></div>
        </div>`;
      el.appendChild(row);
    }
  }

  function renderSpikeGrid(sample) {
    const el = $("model-spikes");
    el.innerHTML = "";
    let maxV = 0.0001;
    for (const v of sample) {
      if (Math.abs(v) > maxV) maxV = Math.abs(v);
    }
    for (let i = 0; i < Math.min(64, sample.length); i++) {
      const norm = Math.max(0, Math.min(1, Math.abs(sample[i]) / maxV));
      const cell = document.createElement("div");
      cell.className = "spike-cell";
      cell.title = `x[${i}] = ${sample[i].toFixed(3)}`;
      cell.style.background = `rgba(56, 189, 248, ${(0.08 + norm * 0.9).toFixed(2)})`;
      el.appendChild(cell);
    }
  }

  async function doModelStep() {
    if (!modelState || modelState.ended) return false;
    const pred = await refreshModelPrediction();
    if (!pred || !pred.chosen_action) {
      modelState.ended = true;
      modelState.reward -= 10;
      updateModelBoardUI("Deadlock", "badge-dead");
      $("model-banner").textContent = "Tidak ada aksi legal (deadlock).";
      $("model-banner").className = "banner banner-dead";
      return false;
    }

    const res = stepBoard(modelState.board, modelState.current, pred.chosen_action);
    modelState.current = res.state;
    modelState.steps += 1;
    modelState.reward += res.moved ? -1 : -2;

    if (isWon(modelState.board, modelState.current)) {
      modelState.reward += 100;
      modelState.ended = true;
      updateModelBoardUI("Menang!", "badge-win");
      $("model-banner").textContent = `Model menyelesaikan ${modelState.level} dalam ${modelState.steps} langkah (reward ${modelState.reward}).`;
      $("model-banner").className = "banner banner-win";
      stopModelLoop();
      return false;
    }
    if (isDeadlocked(modelState.board, modelState.current)) {
      modelState.reward -= 10;
      modelState.ended = true;
      updateModelBoardUI("Deadlock", "badge-dead");
      $("model-banner").textContent = `Model mengalami deadlock di langkah ${modelState.steps}. Coba latih lebih lama di tab Cara ML Belajar.`;
      $("model-banner").className = "banner banner-dead";
      stopModelLoop();
      return false;
    }
    if (modelState.steps >= modelState.maxSteps) {
      modelState.ended = true;
      updateModelBoardUI("Timeout", "badge-dead");
      $("model-banner").textContent = `Model mencapai batas ${modelState.maxSteps} langkah (timeout).`;
      $("model-banner").className = "banner banner-info";
      stopModelLoop();
      return false;
    }

    $("model-banner").className = "banner hidden";
    updateModelBoardUI("Berjalan", "badge-run");
    await refreshModelPrediction();
    return true;
  }

  function scheduleNextModelStep() {
    if (!modelRunning) return;
    const delay = Number($("model-speed").value) || 320;
    modelTimer = setTimeout(async () => {
      const cont = await doModelStep();
      if (cont && modelRunning) {
        scheduleNextModelStep();
      }
    }, delay);
  }

  $("model-play").addEventListener("click", () => {
    if (modelRunning) {
      stopModelLoop();
      return;
    }
    if (modelState.ended) {
      initModel($("model-level").value);
    }
    modelRunning = true;
    $("model-play").textContent = "⏸ Jeda";
    scheduleNextModelStep();
  });

  $("model-step").addEventListener("click", () => {
    stopModelLoop();
    doModelStep();
  });

  $("model-reset").addEventListener("click", () => {
    $("model-banner").className = "banner hidden";
    initModel($("model-level").value);
  });

  $("model-level").addEventListener("change", (e) => {
    $("model-banner").className = "banner hidden";
    initModel(e.target.value);
  });

  $("model-network").addEventListener("change", () => {
    $("model-banner").className = "banner hidden";
    $("model-neurons").disabled = $("model-network").value !== "lightweight";
    refreshSavedCheckpointBadges().then(() => refreshModelPrediction()).then(() => fetchStatus());
  });

  $("model-neurons").addEventListener("change", () => {
    $("model-banner").className = "banner hidden";
    refreshModelPrediction().then(() => fetchStatus());
  });

  $("train-network").addEventListener("change", () => {
    $("train-neurons").disabled = $("train-network").value !== "lightweight";
  });

  $("model-speed").addEventListener("input", (e) => {
    $("model-speed-label").textContent = `${e.target.value} ms`;
  });

  $("btn-load-ckpt").addEventListener("click", async () => {
    const res = await fetch("/api/model/load-checkpoint", { method: "POST" });
    const data = await res.json();
    const banner = $("model-banner");
    if (res.ok) {
      banner.textContent = `Checkpoint dimuat dari ${data.source} (dimensi ${data.dimension}).`;
      banner.className = "banner banner-win";
      await fetchStatus();
      await refreshModelPrediction();
    } else {
      banner.textContent = data.error || "Gagal memuat checkpoint.";
      banner.className = "banner banner-dead";
    }
  });

  $("btn-reset-policy").addEventListener("click", async () => {
    await fetch("/api/model/reset", { method: "POST" });
    await fetchStatus();
    await refreshModelPrediction();
    $("model-banner").textContent = "Bobot policy direset ke kondisi awal (belum dilatih).";
    $("model-banner").className = "banner banner-info";
  });

  // ==================== TAB 3: HOW ML LEARNS ====================
  function showStage(stageKey) {
    const st = PIPELINE_STAGES[stageKey];
    if (!st) return;
    document.querySelectorAll(".pipe-node").forEach((n) => {
      n.classList.toggle("active", n.dataset.stage === stageKey);
    });
    $("stage-detail").innerHTML = `
      <h3>${st.title}</h3>
      <p class="muted" style="line-height:1.55;font-size:0.9rem">${st.desc}</p>
      <div class="formula-box">${st.formula}</div>
      <p class="small muted" style="margin-top:8px">${st.extra}</p>
    `;
  }

  document.querySelectorAll(".pipe-node").forEach((node) => {
    node.addEventListener("click", () => showStage(node.dataset.stage));
  });

  function drawRewardChart(metrics) {
    const svg = $("chart-reward");
    const W = 500, H = 180, pad = { l: 42, r: 12, t: 12, b: 24 };
    if (!metrics.length) {
      svg.innerHTML = `<text x="250" y="95" text-anchor="middle" fill="#64748b" font-size="13">Belum ada data training</text>`;
      return;
    }
    const vals = metrics.map((m) => m.reward);
    const minY = Math.min(...vals, -20);
    const maxY = Math.max(...vals, 20);
    const spanY = maxY - minY || 1;
    const xPos = (i) => pad.l + (metrics.length === 1 ? 0 : (i / (metrics.length - 1)) * (W - pad.l - pad.r));
    const yPos = (v) => H - pad.b - ((v - minY) / spanY) * (H - pad.t - pad.b);

    const rawPts = metrics.map((m, i) => `${xPos(i).toFixed(1)},${yPos(m.reward).toFixed(1)}`).join(" ");
    const avgPts = metrics.map((_, i) => {
      const start = Math.max(0, i - 9);
      const slice = metrics.slice(start, i + 1);
      const avg = slice.reduce((a, b) => a + b.reward, 0) / slice.length;
      return `${xPos(i).toFixed(1)},${yPos(avg).toFixed(1)}`;
    }).join(" ");

    const zeroY = yPos(0);
    svg.innerHTML = `
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#334155" />
      <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#334155" />
      ${zeroY >= pad.t && zeroY <= H - pad.b ? `<line x1="${pad.l}" y1="${zeroY}" x2="${W - pad.r}" y2="${zeroY}" stroke="#475569" stroke-dasharray="4 4"/>` : ""}
      <text x="${pad.l - 6}" y="${pad.t + 8}" text-anchor="end" fill="#94a3b8" font-size="10">${maxY.toFixed(0)}</text>
      <text x="${pad.l - 6}" y="${H - pad.b}" text-anchor="end" fill="#94a3b8" font-size="10">${minY.toFixed(0)}</text>
      <text x="${W - pad.r}" y="${H - 6}" text-anchor="end" fill="#94a3b8" font-size="10">Ep ${metrics.length}</text>
      <polyline fill="none" stroke="#f59e0b" stroke-opacity="0.55" stroke-width="1.5" points="${rawPts}" />
      <polyline fill="none" stroke="#10b981" stroke-width="2.4" points="${avgPts}" />
    `;
  }

  function drawStepsChart(metrics) {
    const svg = $("chart-steps");
    const W = 500, H = 180, pad = { l: 42, r: 12, t: 12, b: 24 };
    if (!metrics.length) {
      svg.innerHTML = `<text x="250" y="95" text-anchor="middle" fill="#64748b" font-size="13">Belum ada data training</text>`;
      return;
    }
    const maxS = Math.max(...metrics.map((m) => m.steps), 10);
    const xPos = (i) => pad.l + (metrics.length === 1 ? 0 : (i / (metrics.length - 1)) * (W - pad.l - pad.r));
    const yPos = (v) => H - pad.b - (v / maxS) * (H - pad.t - pad.b);

    const dots = metrics.map((m, i) => {
      const col = m.success ? "#10b981" : m.deadlock ? "#f43f5e" : "#38bdf8";
      return `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(m.steps).toFixed(1)}" r="2.6" fill="${col}" opacity="0.85"/>`;
    }).join("");

    svg.innerHTML = `
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#334155" />
      <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#334155" />
      <text x="${pad.l - 6}" y="${pad.t + 8}" text-anchor="end" fill="#94a3b8" font-size="10">${maxS}</text>
      <text x="${pad.l - 6}" y="${H - pad.b}" text-anchor="end" fill="#94a3b8" font-size="10">0</text>
      <text x="${W - pad.r}" y="${H - 6}" text-anchor="end" fill="#94a3b8" font-size="10">Ep ${metrics.length}</text>
      ${dots}
    `;
  }

  function renderTrace(trace) {
    const body = $("trace-body");
    if (!trace || !trace.length) {
      body.innerHTML = `<tr><td colspan="7" class="muted center">Tidak ada data trace episode.</td></tr>`;
      return;
    }
    body.innerHTML = trace.map((t) => {
      const adv = Number(t.advantage || 0);
      const isPos = adv >= 0;
      const badge = isPos
        ? `<span class="stat-badge badge-win">Naikkan peluang</span>`
        : `<span class="stat-badge badge-dead">Turunkan peluang</span>`;
      return `
        <tr>
          <td>${t.step}</td>
          <td><strong>${DIR_ARROW[t.action] || ""} ${t.action}</strong></td>
          <td>${Number(t.reward).toFixed(1)}</td>
          <td>${Number(t.return).toFixed(2)}</td>
          <td>${Number(t.value).toFixed(2)}</td>
          <td class="${isPos ? "pos" : "neg"}"><strong>${adv >= 0 ? "+" : ""}${adv.toFixed(2)}</strong></td>
          <td>${badge}</td>
        </tr>`;
    }).join("");
  }

  function updateTrainStats(totalEp) {
    const n = trainMetrics.length;
    $("tr-ep").textContent = `${n} / ${totalEp}`;
    if (!n) return;
    const wins = trainMetrics.filter((m) => m.success).length;
    $("tr-winrate").textContent = `${((wins / n) * 100).toFixed(1)}%`;
    const recent = trainMetrics.slice(-20);
    const avgR = recent.reduce((a, b) => a + b.reward, 0) / recent.length;
    const avgS = recent.reduce((a, b) => a + b.steps, 0) / recent.length;
    $("tr-avg-reward").textContent = avgR.toFixed(1);
    $("tr-avg-steps").textContent = avgS.toFixed(1);
  }

  function startTraining() {
    if (trainES) {
      trainES.close();
      trainES = null;
    }
    trainMetrics = [];
    const level = $("train-level").value;
    const mode = $("train-network").value;
    const neurons = Number($("train-neurons").value) || 256;
    const episodes = Number($("train-episodes").value) || 800;
    const maxSteps = Number($("train-maxsteps").value) || 50;
    const lr = Number($("train-lr").value) || 0.08;
    const gamma = Number($("train-gamma").value) || 0.99;
    const seed = Number($("train-seed").value) || 1;
    const save = $("train-save").checked ? "true" : "false";
    const shaping = $("train-shaping").checked ? "true" : "false";
    const resume = $("train-resume").checked ? "true" : "false";

    drawRewardChart([]);
    drawStepsChart([]);
    $("train-done-banner").className = "banner hidden";
    $("train-start").disabled = true;
    $("train-stop").disabled = false;
    $("tr-status").textContent = "Training...";
    $("tr-status").className = "stat-badge badge-run";

    const qs = new URLSearchParams({
      level, network_mode: mode, neurons, episodes, max_steps: maxSteps, lr, gamma, seed, save, shaping, resume,
    });
    trainES = new EventSource(`/api/train/stream?${qs.toString()}`);

    trainES.addEventListener("episode", (ev) => {
      const m = JSON.parse(ev.data);
      trainMetrics.push(m);
      updateTrainStats(episodes);
      const stepDraw = episodes > 1000 ? 25 : episodes > 400 ? 10 : 2;
      if (trainMetrics.length % stepDraw === 0 || trainMetrics.length <= 20 || trainMetrics.length === episodes) {
        drawRewardChart(trainMetrics);
        drawStepsChart(trainMetrics);
      }
    });

    trainES.addEventListener("done", (ev) => {
      const data = JSON.parse(ev.data);
      trainES.close();
      trainES = null;
      $("train-start").disabled = false;
      $("train-stop").disabled = true;
      $("tr-status").textContent = data.stopped ? "Dihentikan" : "Selesai";
      $("tr-status").className = data.stopped ? "stat-badge badge-dead" : "stat-badge badge-win";
      drawRewardChart(trainMetrics);
      drawStepsChart(trainMetrics);
      renderTrace(data.trace || []);
      const savedText = data.saved_path ? ` Disimpan ke ${data.saved_path}.` : "";
      const bestText = data.best_episode
        ? ` Best greedy snapshot: ep ${data.best_episode} (menang ${data.best_wins}/${data.best_total}, ${data.best_steps} langkah).`
        : "";
      const resText = data.resumed ? " [Dilanjutkan dari checkpoint]" : "";
      $("train-done-banner").textContent = `Training selesai${resText} (${data.episodes} episode dalam ${data.elapsed_ms} ms).${bestText}${savedText} Model terbaik langsung aktif di tab "Model Bermain".`;
      $("train-done-banner").className = data.best_wins > 0 ? "banner banner-win" : "banner banner-info";
      fetchStatus();
      refreshSavedCheckpointBadges();
      if ($("model-network").value === mode && mode === "lightweight") {
        $("model-neurons").value = String(neurons);
      }
    });

    trainES.addEventListener("error", (ev) => {
      let msg = "Terjadi kesalahan saat training.";
      try {
        if (ev.data) msg = JSON.parse(ev.data).error || msg;
      } catch (_) {}
      if (trainES) {
        trainES.close();
        trainES = null;
      }
      $("train-start").disabled = false;
      $("train-stop").disabled = true;
      $("tr-status").textContent = "Error";
      $("tr-status").className = "stat-badge badge-dead";
      $("train-done-banner").textContent = msg;
      $("train-done-banner").className = "banner banner-dead";
    });
  }

  $("train-start").addEventListener("click", startTraining);
  $("train-stop").addEventListener("click", async () => {
    await fetch("/api/train/stop", { method: "POST" });
  });

  // ==================== TAB 4: EVALUASI 5 INDIKATOR ====================
  async function runEvaluation() {
    const btn = $("eval-run");
    const banner = $("eval-banner");
    btn.disabled = true;
    btn.textContent = "Mengevaluasi...";
    banner.textContent = "Menjalankan evaluasi 5 indikator...";
    banner.className = "banner banner-info";

    try {
      const payload = {
        network_mode: $("eval-network").value,
        neurons: parseInt($("eval-neurons").value, 10) || 256,
        levels: $("eval-levels").value.trim() || "all",
        max_steps: parseInt($("eval-maxsteps").value, 10) || 100,
        random_episodes: parseInt($("eval-random").value, 10) || 0,
        save_report: $("eval-save").checked,
      };
      const res = await fetch("/api/eval", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Evaluasi gagal");
      }

      const sr = data.success_rate || {};
      $("ev-success").textContent = `${(sr.rate_pct ?? 0).toFixed(1)}%`;
      $("ev-success-sub").textContent = `${sr.solved_levels ?? 0} / ${sr.total_levels ?? 0} level selesai`;

      const se = data.step_efficiency || {};
      $("ev-steps").textContent = se.solved_levels > 0 ? `${se.avg_steps_solved.toFixed(1)}` : "—";
      $("ev-steps-sub").textContent = se.solved_levels > 0
        ? `Min ${se.min_steps_solved} · Max ${se.max_steps_solved} · Semua ${(se.avg_steps_all ?? 0).toFixed(1)}`
        : `Rata-rata semua level: ${(se.avg_steps_all ?? 0).toFixed(1)}`;

      const cv = data.convergence || {};
      $("ev-conv").textContent = cv.available ? (cv.converged ? `Ep ${cv.episodes_to_converge}` : "Belum") : "N/A";
      $("ev-conv-sub").textContent = cv.status || "Data training tidak tersedia";

      const ef = data.training_effectiveness || {};
      const sign = (ef.delta_success_pct ?? 0) >= 0 ? "+" : "";
      $("ev-eff").textContent = ef.available ? `${sign}${(ef.delta_success_pct ?? 0).toFixed(1)}%` : "N/A";
      $("ev-eff-sub").textContent = ef.available
        ? `Awal ${ef.initial_success_pct.toFixed(1)}% → Akhir ${ef.final_success_pct.toFixed(1)}% (ΔReward ${ef.delta_avg_reward >= 0 ? "+" : ""}${ef.delta_avg_reward.toFixed(1)})`
        : "Jalankan training untuk mengukur efektivitas";

      const gn = data.generalization || {};
      $("ev-gen").textContent = gn.available ? `${(gn.unseen_success_rate_pct ?? 0).toFixed(1)}%` : "N/A";
      $("ev-gen-sub").textContent = gn.available
        ? `Unseen ${gn.unseen_solved}/${gn.unseen_total} · Seen ${gn.seen_solved}/${gn.seen_total} · Gap ${gn.generalization_gap_pct.toFixed(1)}%`
        : (gn.note || "Semua level ada di training");

      $("eval-meta").textContent = `Mode: ${data.mode || payload.network_mode} · Sumber: ${data.checkpoint || "-"} · Avg Reward: ${(data.avg_reward ?? 0).toFixed(1)} · Total Inferensi: ${data.total_inference_ms ?? 0} ms`;

      const tbody = $("eval-table-body");
      tbody.innerHTML = "";
      for (const r of (data.results || [])) {
        const tr = document.createElement("tr");
        const splitLabel = r.seen_in_training === true ? "Train" : (r.seen_in_training === false ? "Unseen" : "—");
        const statusLabel = r.success ? "Menang" : (r.deadlock ? "Deadlock" : (r.loop ? "Loop" : "Timeout"));
        const statusCls = r.success ? "pos" : "neg";
        const rbText = r.random_baseline
          ? `${(r.random_baseline.success_rate * 100).toFixed(0)}% (${r.random_baseline.successes}/${r.random_baseline.episodes})`
          : "—";
        tr.innerHTML = `
          <td><strong>${r.level}</strong></td>
          <td>${splitLabel}</td>
          <td class="${statusCls}"><strong>${statusLabel}</strong></td>
          <td>${r.steps}</td>
          <td>${Number(r.reward).toFixed(1)}</td>
          <td>${r.inference_ms}</td>
          <td>${rbText}</td>
        `;
        tbody.appendChild(tr);
      }

      banner.textContent = `Evaluasi selesai: ${sr.solved_levels ?? 0}/${sr.total_levels ?? 0} level berhasil (${(sr.rate_pct ?? 0).toFixed(1)}%).`;
      banner.className = (sr.solved_levels ?? 0) > 0 ? "banner banner-win" : "banner banner-info";
    } catch (err) {
      banner.textContent = err.message || "Gagal menjalankan evaluasi.";
      banner.className = "banner banner-dead";
    } finally {
      btn.disabled = false;
      btn.textContent = "▶ Jalankan Evaluasi";
    }
  }

  if ($("eval-run")) {
    $("eval-run").addEventListener("click", runEvaluation);
  }

  // ==================== BOOT ====================
  async function boot() {
    showStage("state");
    drawRewardChart([]);
    drawStepsChart([]);
    await fetchLevels();
    await fetchStatus();
    if (levels.length > 0) {
      initPlay(levels[0].name);
      initModel(levels[0].name);
    }
    try {
      const lastRes = await fetch("/api/train/last");
      const last = await lastRes.json();
      if (last.metrics && last.metrics.length) {
        trainMetrics = last.metrics;
        updateTrainStats(last.metrics.length);
        drawRewardChart(trainMetrics);
        drawStepsChart(trainMetrics);
      }
      if (last.trace && last.trace.length) {
        renderTrace(last.trace);
      }
    } catch (_) {}
  }

  boot();
})();
