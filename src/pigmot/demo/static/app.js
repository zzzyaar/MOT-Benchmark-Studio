const state = {
  info: null,
  benchmark: null,
  mode: "batch", // "batch" | "live"
  activeSourceId: null,
  activeSourceKind: "video",
  activeSourceLabel: "",
  // Batch job state
  runId: null,
  jobTimer: null,
  completedTrackers: [],
  activeTracker: null,
  rightTracker: null,
  sideBySide: false,
  totalFrames: 0,
  nativeFps: 5,
  currentFrame: 1,
  playing: false,
  playTimer: null,
  metrics: [],
  // Live state
  liveStatsTimer: null,
  // Benchmark active seq
  benchSeq: "overall",
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $("toastMsg");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 3200);
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `请求失败 (${res.status})`);
  }
  return data;
}

// ------------------------------------------------------------------
// SVG Chart Helpers (offline, zero external CDN dependencies)
// ------------------------------------------------------------------
function renderGroupedBarChart(containerEl, items, series, maxYOverride = null, unit = "") {
  if (!items.length) {
    containerEl.innerHTML = "";
    return;
  }
  const W = 580;
  const H = 225;
  const padL = 42;
  const padR = 14;
  const padT = 26;
  const padB = 34;
  const chartW = W - padL - padR;
  const chartH = H - padT - padB;

  let maxVal = maxYOverride;
  if (maxVal === null) {
    maxVal = 10;
    items.forEach((it) => {
      series.forEach((s) => {
        if (Number(it[s.key]) > maxVal) maxVal = Number(it[s.key]);
      });
    });
    maxVal = maxVal * 1.18;
  }

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block">`;
  // Legend
  let lx = padL;
  series.forEach((s) => {
    svg += `<rect x="${lx}" y="4" width="11" height="11" rx="2" fill="${s.color}" />`;
    svg += `<text x="${lx + 15}" y="14" fill="#cbd5e1" font-size="11">${s.label}</text>`;
    lx += s.label.length * 10 + 40;
  });

  // Grid lines
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const y = padT + chartH - frac * chartH;
    const val = Math.round(maxVal * frac);
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1e293b" stroke-dasharray="3 3" />`;
    svg += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10">${val}${unit}</text>`;
  }

  const groupW = chartW / items.length;
  const barW = Math.min(24, (groupW * 0.72) / series.length);
  const gap = 3;

  items.forEach((it, idx) => {
    const cx = padL + idx * groupW + groupW / 2;
    const totalBarsW = series.length * barW + (series.length - 1) * gap;
    const startX = cx - totalBarsW / 2;

    series.forEach((s, si) => {
      const val = Number(it[s.key] || 0);
      const bh = Math.max(1, (val / maxVal) * chartH);
      const bx = startX + si * (barW + gap);
      const by = padT + chartH - bh;
      svg += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${s.color}" />`;
      svg += `<text x="${(bx + barW / 2).toFixed(1)}" y="${(by - 4).toFixed(1)}" text-anchor="middle" fill="#e2e8f0" font-size="9.5">${val.toFixed(val >= 100 ? 0 : 1)}</text>`;
    });

    svg += `<text x="${cx.toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600">${it.short || it.name}</text>`;
  });

  svg += "</svg>";
  containerEl.innerHTML = svg;
}

function renderSingleBarChart(containerEl, items, valueKey, colorPicker, suffix = "") {
  if (!items.length) {
    containerEl.innerHTML = "";
    return;
  }
  const W = 540;
  const H = 225;
  const padL = 42;
  const padR = 14;
  const padT = 22;
  const padB = 34;
  const chartW = W - padL - padR;
  const chartH = H - padT - padB;

  let maxVal = 5;
  items.forEach((it) => {
    const v = Number(it[valueKey] || 0);
    if (v > maxVal) maxVal = v;
  });
  maxVal = maxVal * 1.22;

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block">`;
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const y = padT + chartH - frac * chartH;
    const val = Math.round(maxVal * frac);
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1e293b" stroke-dasharray="3 3" />`;
    svg += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10">${val}</text>`;
  }

  const groupW = chartW / items.length;
  const barW = Math.min(44, groupW * 0.52);

  items.forEach((it, idx) => {
    const cx = padL + idx * groupW + groupW / 2;
    const val = Number(it[valueKey] || 0);
    const bh = Math.max(2, (val / maxVal) * chartH);
    const bx = cx - barW / 2;
    const by = padT + chartH - bh;
    const col = colorPicker(it, idx);
    svg += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="${col}" />`;
    svg += `<text x="${cx.toFixed(1)}" y="${(by - 5).toFixed(1)}" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700">${val}${suffix}</text>`;
    svg += `<text x="${cx.toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600">${it.short || it.name}</text>`;
  });

  svg += "</svg>";
  containerEl.innerHTML = svg;
}

// ------------------------------------------------------------------
// Telemetry Table & Badges
// ------------------------------------------------------------------
function updateTelemetryUI(meta, speedLabelText = "--") {
  $("curPigCount").textContent = `${meta.total_pigs || 0} 个`;
  $("curFpsVal").textContent = speedLabelText;
  const cc = meta.cls_counts || {};
  $("cntEat").textContent = cc.eat ?? 0;
  $("cntLie").textContent = cc.lie ?? 0;
  $("cntStand").textContent = cc.stand ?? 0;
  $("cntOther").textContent = cc.other ?? 0;

  const tbody = $("idTableBody");
  const rows = meta.id_rows || [];
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">当前帧暂无目标</td></tr>`;
    return;
  }
  tbody.innerHTML = rows
    .slice(0, 40)
    .map(
      (r) => `
      <tr>
        <td><strong>#${r.id}</strong></td>
        <td>${r.cur}</td>
        <td>${r.frames}</td>
        <td>${r.main}</td>
      </tr>`
    )
    .join("");
}

// ------------------------------------------------------------------
// Initialization & Source Handling
// ------------------------------------------------------------------
async function refreshSystemInfo() {
  const info = await apiJson("/api/info");
  state.info = info;

  const dot = $("modelDot");
  const txt = $("modelStatusText");
  if (info.model_error) {
    dot.className = "dot dot-err";
    txt.textContent = `模型错误: ${info.model_error}`;
  } else if (info.model_ready) {
    dot.className = "dot dot-ok";
    txt.textContent = `${info.weights} · ${info.device} 就绪`;
  } else {
    dot.className = "dot dot-warn";
    txt.textContent = `正在加载 ${info.weights}...`;
    setTimeout(refreshSystemInfo, 900);
  }

  // Populate presets once
  const sel = $("presetSelect");
  if (!sel.options.length && info.presets.length) {
    info.presets.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = `${p.label} (${p.frames}帧 · ${p.size_mb}MB)`;
      sel.appendChild(opt);
    });
    selectPresetSource(info.presets[0].id);
  } else if (!sel.options.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "未检测到内置测试视频（请上传本地视频）";
    sel.appendChild(opt);
  }

  // Populate trackers once
  const listEl = $("batchTrackerList");
  const liveSel = $("liveTrackerSelect");
  if (!listEl.children.length) {
    const defaultChecked = new Set(["ocsort", "tracktrack", "botsort", "bytetrack"]);
    info.trackers.forEach((t) => {
      const item = document.createElement("label");
      item.className = "tracker-item";
      const tag = t.id === "ocsort" ? "HOTA第一" : t.id === "tracktrack" ? "IDSW最低" : t.id === "botsort" ? "FP最低" : t.id === "deepsort" ? "ReID特征" : "轻量基线";
      item.innerHTML = `
        <span class="tracker-item-left">
          <input type="checkbox" class="batch-trk-chk" value="${t.id}" ${defaultChecked.has(t.id) ? "checked" : ""} />
          <span>${t.name}</span>
        </span>
        <span class="tracker-tag">${tag}</span>`;
      listEl.appendChild(item);

      const opt = document.createElement("option");
      opt.value = t.id;
      opt.textContent = t.name;
      liveSel.appendChild(opt);
    });
    liveSel.value = "tracktrack";
  }
}

function selectPresetSource(sourceId) {
  if (!sourceId || !state.info) return;
  const preset = state.info.presets.find((p) => p.id === sourceId);
  if (!preset) return;
  state.activeSourceId = preset.id;
  state.activeSourceKind = preset.kind;
  state.activeSourceLabel = preset.label;
  $("activeSourceBadge").textContent = `当前输入：${preset.label}`;
  if (state.mode === "batch" || !state.liveStatsTimer) {
    $("stageImage").src = `/api/preview/${encodeURIComponent(preset.id)}?t=${Date.now()}`;
  }
}

async function handleFileUpload(file) {
  if (!file) return;
  try {
    $("activeSourceBadge").textContent = `正在上传 ${file.name}...`;
    const buf = await file.arrayBuffer();
    const meta = await apiJson("/api/upload", {
      method: "POST",
      headers: { "X-Filename": encodeURIComponent(file.name) },
      body: buf,
    });
    state.activeSourceId = meta.id;
    state.activeSourceKind = meta.kind;
    state.activeSourceLabel = meta.name;
    $("activeSourceBadge").textContent = `已加载本地${meta.kind === "image" ? "图片" : "视频"}：${meta.name}`;
    $("stageImage").src = `/api/preview/${encodeURIComponent(meta.id)}?t=${Date.now()}`;
    showToast(`已载入本地文件：${meta.name}`);
  } catch (err) {
    showToast(`上传失败: ${err.message}`);
  }
}

// ------------------------------------------------------------------
// Mode Switch (Batch Offline Compare vs Optional Live)
// ------------------------------------------------------------------
function setMode(mode) {
  state.mode = mode;
  $("btnModeBatch").classList.toggle("active", mode === "batch");
  $("btnModeLive").classList.toggle("active", mode === "live");

  const isBatch = mode === "batch";
  $("batchFrameLimitRow").classList.toggle("hidden", !isBatch);
  $("batchTrackerList").classList.toggle("hidden", !isBatch);
  $("batchQuickSelect").classList.toggle("hidden", !isBatch);
  $("batchActions").classList.toggle("hidden", !isBatch);
  $("batchPlayerControls").classList.toggle("hidden", !isBatch);
  $("resultSwitcherBar").classList.toggle("hidden", !isBatch);
  $("runComparePanel").classList.toggle("hidden", !isBatch);

  $("liveSourceExtra").classList.toggle("hidden", isBatch);
  $("liveTrackerRow").classList.toggle("hidden", isBatch);
  $("liveActions").classList.toggle("hidden", isBatch);
  $("livePlayerControls").classList.toggle("hidden", isBatch);

  if (isBatch) {
    stopLive();
  } else {
    pausePlayback();
    $("viewportDual").classList.add("hidden");
    $("viewportSingle").classList.remove("hidden");
  }
}

// ------------------------------------------------------------------
// Batch Multi-Tracker Inference & Smooth Frame-Synced Playback
// ------------------------------------------------------------------
async function startBatchInference() {
  if (!state.activeSourceId) {
    showToast("请先选择内置测试视频或上传本地视频。");
    return;
  }
  if (state.activeSourceKind !== "video") {
    showToast("当前选择的是图片，请切换到“实时逐帧推理”模式进行单图检测。");
    return;
  }
  const trackers = Array.from(document.querySelectorAll(".batch-trk-chk:checked")).map((c) => c.value);
  if (!trackers.length) {
    showToast("请至少勾选一种跟踪算法。");
    return;
  }

  pausePlayback();
  clearInterval(state.jobTimer);

  try {
    $("btnStartBatch").disabled = true;
    $("btnCancelBatch").classList.remove("hidden");
    $("batchProgressBox").classList.remove("hidden");
    $("batchStageText").textContent = "正在提交批量推理任务...";
    $("batchPctText").textContent = "0%";
    $("batchProgressBar").style.width = "0%";

    const payload = {
      source_id: state.activeSourceId,
      trackers,
      conf_thres: Number($("confSlider").value),
      agnostic_nms: $("chkAgnostic").checked,
      max_frames: Number($("maxFramesSelect").value),
      show_trails: $("chkTrails").checked,
      show_conf: $("chkConf").checked,
    };
    const res = await apiJson("/api/batch/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.runId = res.run_id;
    state.completedTrackers = [];
    state.activeTracker = null;
    state.jobTimer = setInterval(pollBatchStatus, 350);
  } catch (err) {
    $("btnStartBatch").disabled = false;
    $("btnCancelBatch").classList.add("hidden");
    showToast(err.message);
  }
}

async function pollBatchStatus() {
  if (!state.runId) return;
  try {
    const job = await apiJson(`/api/batch/${state.runId}/status`);
    $("batchStageText").textContent = job.stage;
    $("batchPctText").textContent = `${job.progress}%`;
    $("batchProgressBar").style.width = `${job.progress}%`;

    state.totalFrames = job.total_frames || 0;
    state.nativeFps = job.native_fps || 5;
    state.metrics = job.metrics || [];

    if (job.completed_trackers.length !== state.completedTrackers.length) {
      state.completedTrackers = [...job.completed_trackers];
      renderResultSwitcherPills();
      renderRunComparisonPanel(job);
      if (!state.activeTracker && state.completedTrackers.length) {
        state.activeTracker = state.completedTrackers[0];
        state.currentFrame = 1;
        enablePlayerControls(true);
        await showBatchFrame(1);
      }
    }

    if (job.status === "done") {
      clearInterval(state.jobTimer);
      state.jobTimer = null;
      $("btnStartBatch").disabled = false;
      $("btnCancelBatch").classList.add("hidden");
      renderResultSwitcherPills();
      renderRunComparisonPanel(job);
      enablePlayerControls(true);
      showToast(`批量推理完成！共生成 ${state.completedTrackers.length} 组算法对比视频，开始流畅播放`);
      startPlayback();
    } else if (job.status === "error" || job.status === "canceled") {
      clearInterval(state.jobTimer);
      state.jobTimer = null;
      $("btnStartBatch").disabled = false;
      $("btnCancelBatch").classList.add("hidden");
      showToast(job.error || "推理已停止");
    }
  } catch (err) {
    clearInterval(state.jobTimer);
    $("btnStartBatch").disabled = false;
    $("btnCancelBatch").classList.add("hidden");
    showToast(err.message);
  }
}

function renderResultSwitcherPills() {
  const wrap = $("trackerResultPills");
  const compWrap = $("compareToggleWrap");
  const rightSel = $("compareRightSelect");
  if (!state.completedTrackers.length) {
    wrap.innerHTML = `<span class="muted-text">等待完成首个跟踪算法...</span>`;
    compWrap.classList.add("hidden");
    return;
  }
  const nameMap = Object.fromEntries((state.info?.trackers || []).map((t) => [t.id, t.short]));
  wrap.innerHTML = "";
  state.completedTrackers.forEach((trk) => {
    const btn = document.createElement("button");
    btn.className = `pill ${trk === state.activeTracker ? "active" : ""}`;
    btn.textContent = nameMap[trk] || trk;
    btn.onclick = async () => {
      state.activeTracker = trk;
      renderResultSwitcherPills();
      await showBatchFrame(state.currentFrame);
    };
    wrap.appendChild(btn);
  });

  if (state.completedTrackers.length >= 2) {
    compWrap.classList.remove("hidden");
    const prevRight = state.rightTracker || state.completedTrackers[1];
    rightSel.innerHTML = "";
    state.completedTrackers.forEach((trk) => {
      const opt = document.createElement("option");
      opt.value = trk;
      opt.textContent = `对比: ${nameMap[trk] || trk}`;
      rightSel.appendChild(opt);
    });
    state.rightTracker = state.completedTrackers.includes(prevRight) ? prevRight : state.completedTrackers[1];
    rightSel.value = state.rightTracker;
    rightSel.classList.toggle("hidden", !state.sideBySide);
  } else {
    compWrap.classList.add("hidden");
  }
}

function enablePlayerControls(enabled) {
  $("btnPlayPause").disabled = !enabled;
  $("btnReplay").disabled = !enabled;
  $("timelineSlider").disabled = !enabled;
  $("btnScreenshot").disabled = !enabled;
  $("btnExportCsv").disabled = !enabled;
  $("timelineSlider").max = Math.max(1, state.totalFrames);
}

async function showBatchFrame(frameIdx) {
  if (!state.runId || !state.activeTracker || !state.totalFrames) return;
  const clamped = Math.max(1, Math.min(state.totalFrames, frameIdx));
  state.currentFrame = clamped;
  $("timelineSlider").value = clamped;
  $("frameCounterLabel").textContent = `${clamped} / ${state.totalFrames}`;

  const nameMap = Object.fromEntries((state.info?.trackers || []).map((t) => [t.id, t.short]));
  const leftUrl = `/api/batch/${state.runId}/frame/${state.activeTracker}/${clamped}`;

  if (state.sideBySide && state.rightTracker) {
    $("viewportSingle").classList.add("hidden");
    $("viewportDual").classList.remove("hidden");
    $("dualLeftTag").textContent = nameMap[state.activeTracker] || state.activeTracker;
    $("dualRightTag").textContent = nameMap[state.rightTracker] || state.rightTracker;
    await Promise.all([
      loadImgPromise($("dualLeftImg"), leftUrl),
      loadImgPromise($("dualRightImg"), `/api/batch/${state.runId}/frame/${state.rightTracker}/${clamped}`),
    ]);
  } else {
    $("viewportDual").classList.add("hidden");
    $("viewportSingle").classList.remove("hidden");
    $("singleTrackerBadge").classList.remove("hidden");
    $("singleTrackerBadge").textContent = `正在回放: ${nameMap[state.activeTracker] || state.activeTracker}`;
    await loadImgPromise($("stageImage"), leftUrl);
  }

  try {
    const meta = await apiJson(`/api/batch/${state.runId}/meta/${state.activeTracker}/${clamped}`);
    const trkMetric = state.metrics.find((m) => m.tracker === state.activeTracker);
    const fpsLabel = trkMetric ? `${trkMetric.e2e_fps} FPS` : "--";
    updateTelemetryUI(meta, fpsLabel);
  } catch (_) {}
}

function loadImgPromise(imgEl, url) {
  return new Promise((resolve) => {
    imgEl.onload = () => resolve();
    imgEl.onerror = () => resolve();
    imgEl.src = url;
  });
}

function startPlayback() {
  if (!state.totalFrames || !state.activeTracker) return;
  state.playing = true;
  $("btnPlayPause").textContent = "暂停";
  scheduleNextFrame();
}

function pausePlayback() {
  state.playing = false;
  $("btnPlayPause").textContent = "播放";
  clearTimeout(state.playTimer);
}

function scheduleNextFrame() {
  if (!state.playing) return;
  const mult = Number($("speedSelect").value) || 3;
  const targetFps = Math.max(2, state.nativeFps * mult);
  const delayMs = Math.round(1000 / targetFps);
  state.playTimer = setTimeout(async () => {
    if (!state.playing) return;
    let nextF = state.currentFrame + 1;
    if (nextF > state.totalFrames) nextF = 1;
    await showBatchFrame(nextF);
    scheduleNextFrame();
  }, delayMs);
}

function renderRunComparisonPanel(job) {
  const metrics = job.metrics || [];
  if (!metrics.length) return;
  $("runCompareEmpty").classList.add("hidden");
  $("runCompareContent").classList.remove("hidden");
  $("runVideoInfoBadge").textContent = `${job.video_name} · ${job.total_frames}帧 · 检测耗时 ${job.detect_time_s}s (${job.detect_fps} FPS)`;

  renderGroupedBarChart(
    $("runSpeedChart"),
    metrics,
    [
      { key: "e2e_fps", label: "综合 FPS (含检测)", color: "#3b82f6" },
      { key: "track_only_fps", label: "纯跟踪 FPS", color: "#10b981" },
    ]
  );

  renderGroupedBarChart(
    $("runTrackChart"),
    metrics,
    [
      { key: "avg_track_frames", label: "平均轨迹长(帧)", color: "#06b6d4" },
      { key: "unique_ids", label: "产生唯一 ID 总数", color: "#f59e0b" },
    ]
  );

  const maxE2e = Math.max(...metrics.map((m) => m.e2e_fps));
  const maxAvgLen = Math.max(...metrics.map((m) => m.avg_track_frames));

  $("runCompareBody").innerHTML = metrics
    .map((m) => {
      const bp = m.behavior_pcts || {};
      const behStr = `eat ${bp.eat ?? 0}% · lie ${bp.lie ?? 0}% · stand ${bp.stand ?? 0}% · other ${bp.other ?? 0}%`;
      return `
        <tr class="${m.tracker === state.activeTracker ? "highlight-row" : ""}">
          <td><strong>${m.name}</strong></td>
          <td>${m.track_ms_per_frame} ms</td>
          <td>${m.track_only_fps}</td>
          <td class="${m.e2e_fps === maxE2e ? "best-val" : ""}">${m.e2e_fps}</td>
          <td>${m.algo_total_s} s</td>
          <td>${m.unique_ids}</td>
          <td class="${m.avg_track_frames === maxAvgLen ? "best-val" : ""}">${m.avg_track_frames}</td>
          <td>${m.continuity_pct}%</td>
          <td>${m.avg_targets_per_frame}</td>
          <td>${behStr}</td>
        </tr>`;
    })
    .join("");
}

// ------------------------------------------------------------------
// Optional Live Single-Tracker Inference Mode
// ------------------------------------------------------------------
async function startLive() {
  const useCam = $("chkLiveCam").checked;
  const sourceMode = useCam ? "camera" : state.activeSourceKind === "image" ? "image" : "video";
  if (sourceMode !== "camera" && !state.activeSourceId) {
    showToast("请先选择视频或图片文件。");
    return;
  }
  try {
    $("singleTrackerBadge").classList.add("hidden");
    await apiJson("/api/live/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source_mode: sourceMode,
        source_id: state.activeSourceId,
        tracker: $("liveTrackerSelect").value,
        conf_thres: Number($("confSlider").value),
        agnostic_nms: $("chkAgnostic").checked,
        show_trails: $("chkTrails").checked,
        show_conf: $("chkConf").checked,
        loop: $("chkLiveLoop").checked,
      }),
    });
    if (sourceMode !== "image") {
      $("stageImage").src = `/api/live/mjpeg?t=${Date.now()}`;
    }
    clearInterval(state.liveStatsTimer);
    state.liveStatsTimer = setInterval(() => pollLiveStats(sourceMode === "image"), 260);
    showToast("已启动实时推理流");
  } catch (err) {
    showToast(err.message);
  }
}

async function pollLiveStats(isSingleImage = false) {
  try {
    const st = await apiJson("/api/live/stats");
    $("liveStatusText").textContent = `${st.status} (${st.frame_idx}/${st.total_frames || "实时"})`;
    updateTelemetryUI(st, `${st.fps || 0} FPS`);
    if (isSingleImage) {
      $("stageImage").src = `/api/live/frame?t=${Date.now()}`;
      if (!st.running) {
        clearInterval(state.liveStatsTimer);
        state.liveStatsTimer = null;
      }
    }
  } catch (_) {}
}

async function stopLive() {
  clearInterval(state.liveStatsTimer);
  state.liveStatsTimer = null;
  try {
    await apiJson("/api/live/stop", { method: "POST" });
  } catch (_) {}
  $("liveStatusText").textContent = "实时推理待机（不会自动启动）";
}

// ------------------------------------------------------------------
// Formal Experiment Benchmark Dashboard (Tab 2 - Req 5)
// ------------------------------------------------------------------
async function loadBenchmarkDashboard() {
  const data = await apiJson("/api/benchmark");
  state.benchmark = data;
  $("benchDatasetNote").textContent = data.dataset_note;

  const summary = data.summary || [];
  const topHota = summary[0];
  const minIdsw = [...summary].sort((a, b) => a.idsw - b.idsw)[0];
  const minFp = [...summary].sort((a, b) => a.fp - b.fp)[0];

  $("benchKpiStrip").innerHTML = `
    <div class="kpi-card">
      <span class="kpi-sub">综合跟踪精度第一 (HOTA)</span>
      <strong class="kpi-main">${topHota.short} · ${topHota.hota}%</strong>
      <span class="kpi-foot">IDF1 ${topHota.idf1}% · MOTA ${topHota.mota}%</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-sub">身份切换最少 (IDSW)</span>
      <strong class="kpi-main" style="color:#34d399">${minIdsw.short} · ${minIdsw.idsw} 次</strong>
      <span class="kpi-foot">1500 测试帧平均每 68 帧仅切换 1 次</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-sub">误检控制最佳 (FP)</span>
      <strong class="kpi-main" style="color:#a78bfa">${minFp.short} · ${minFp.fp} 框</strong>
      <span class="kpi-foot">HOTA ${minFp.hota}% · IDSW ${minFp.idsw}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-sub">共享检测器 (${data.detector.model})</span>
      <strong class="kpi-main" style="color:#fbbf24">mAP@50 ${data.detector.map50}%</strong>
      <span class="kpi-foot">mAP@50:95 ${data.detector.map50_95}% · Epoch ${data.detector.best_epoch} 最优</span>
    </div>
  `;

  $("detectorTableBody").innerHTML = data.detector.per_class
    .map(
      (c) => `
      <tr>
        <td><strong>${c.name}</strong></td>
        <td>${c.p.toFixed(1)}</td>
        <td>${c.r.toFixed(1)}</td>
        <td class="${c.map50 >= 85 ? "best-val" : ""}">${c.map50.toFixed(1)}</td>
      </tr>`
    )
    .join("");

  renderBenchmarkForSeq("overall");
}

function renderBenchmarkForSeq(seqKey) {
  state.benchSeq = seqKey;
  document.querySelectorAll("#benchSeqPills .pill").forEach((p) => {
    p.classList.toggle("active", p.dataset.seq === seqKey);
  });

  const rows =
    seqKey === "overall"
      ? state.benchmark.summary
      : (state.benchmark.per_sequence || [])
          .filter((r) => r.seq === seqKey)
          .sort((a, b) => b.hota - a.hota);

  renderGroupedBarChart(
    $("benchAccChart"),
    rows,
    [
      { key: "hota", label: "HOTA (%)", color: "#3b82f6" },
      { key: "idf1", label: "IDF1 (%)", color: "#10b981" },
      { key: "mota", label: "MOTA (%)", color: "#f59e0b" },
    ],
    102,
    "%"
  );

  renderSingleBarChart(
    $("benchIdswChart"),
    rows,
    "idsw",
    (it) => (it.idsw <= 35 ? "#10b981" : it.idsw <= 70 ? "#3b82f6" : "#ef4444"),
    ""
  );

  const minIdsw = Math.min(...rows.map((r) => r.idsw));
  const minFp = Math.min(...rows.map((r) => r.fp));
  const minFn = Math.min(...rows.map((r) => r.fn));

  $("benchTableBody").innerHTML = rows
    .map(
      (r, idx) => `
      <tr class="${idx === 0 ? "highlight-row" : ""}">
        <td><strong>#${idx + 1}</strong></td>
        <td><strong>${r.name || r.short}</strong></td>
        <td class="${idx === 0 ? "best-val" : ""}">${r.hota.toFixed(2)}</td>
        <td>${r.deta !== undefined ? r.deta.toFixed(2) : "--"}</td>
        <td>${r.assa !== undefined ? r.assa.toFixed(2) : "--"}</td>
        <td>${r.idf1.toFixed(2)}</td>
        <td>${r.mota.toFixed(2)}</td>
        <td class="${r.idsw === minIdsw ? "best-val" : ""}">${r.idsw}</td>
        <td class="${r.fp === minFp ? "best-val" : ""}">${r.fp}</td>
        <td class="${r.fn === minFn ? "best-val" : ""}">${r.fn}</td>
      </tr>`
    )
    .join("");
}

// ------------------------------------------------------------------
// Event Wiring
// ------------------------------------------------------------------
window.addEventListener("DOMContentLoaded", () => {
  // Main tab switching
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Mode toggle
  $("btnModeBatch").addEventListener("click", () => setMode("batch"));
  $("btnModeLive").addEventListener("click", () => setMode("live"));

  // Preset & Upload
  $("presetSelect").addEventListener("change", (e) => selectPresetSource(e.target.value));
  $("btnUpload").addEventListener("click", () => $("fileInput").click());
  $("fileInput").addEventListener("change", (e) => handleFileUpload(e.target.files[0]));

  const dz = $("uploadDropzone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.style.borderColor = "#3b82f6"; });
  dz.addEventListener("dragleave", () => { dz.style.borderColor = "#3b4b63"; });
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.style.borderColor = "#3b4b63";
    if (e.dataTransfer.files?.length) handleFileUpload(e.dataTransfer.files[0]);
  });

  // Quick tracker checkboxes
  $("btnSelectAll").addEventListener("click", () => {
    document.querySelectorAll(".batch-trk-chk").forEach((c) => { c.checked = true; });
  });
  $("btnSelectTop3").addEventListener("click", () => {
    const top3 = new Set(["ocsort", "tracktrack", "botsort"]);
    document.querySelectorAll(".batch-trk-chk").forEach((c) => { c.checked = top3.has(c.value); });
  });

  $("confSlider").addEventListener("input", (e) => {
    $("confValueLabel").textContent = Number(e.target.value).toFixed(2);
  });

  // Batch controls
  $("btnStartBatch").addEventListener("click", startBatchInference);
  $("btnCancelBatch").addEventListener("click", async () => {
    await apiJson("/api/batch/cancel", { method: "POST" });
  });

  // Player controls
  $("btnPlayPause").addEventListener("click", () => {
    if (state.playing) pausePlayback();
    else startPlayback();
  });
  $("btnReplay").addEventListener("click", async () => {
    await showBatchFrame(1);
    startPlayback();
  });
  $("timelineSlider").addEventListener("input", async (e) => {
    pausePlayback();
    await showBatchFrame(Number(e.target.value));
  });
  $("chkSideBySide").addEventListener("change", async (e) => {
    state.sideBySide = e.target.checked;
    $("compareRightSelect").classList.toggle("hidden", !state.sideBySide);
    await showBatchFrame(state.currentFrame);
  });
  $("compareRightSelect").addEventListener("change", async (e) => {
    state.rightTracker = e.target.value;
    await showBatchFrame(state.currentFrame);
  });
  $("btnScreenshot").addEventListener("click", async () => {
    if (!state.runId || !state.activeTracker) return;
    const res = await apiJson(`/api/batch/${state.runId}/screenshot`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tracker: state.activeTracker, frame_idx: state.currentFrame }),
    });
    showToast(`截图已保存: outputs/screenshots/${res.filename}`);
  });
  $("btnExportCsv").addEventListener("click", () => {
    if (!state.runId || !state.activeTracker) return;
    window.location.href = `/api/batch/${state.runId}/export_csv/${state.activeTracker}`;
  });

  // Live controls
  $("btnLiveStart").addEventListener("click", startLive);
  $("btnLivePause").addEventListener("click", async () => {
    try {
      const r = await apiJson("/api/live/pause", { method: "POST" });
      showToast(r.paused ? "已暂停实时推理" : "已继续实时推理");
    } catch (e) { showToast(e.message); }
  });
  $("btnLiveStop").addEventListener("click", stopLive);
  $("btnLiveScreenshot").addEventListener("click", async () => {
    try {
      const r = await apiJson("/api/live/screenshot", { method: "POST" });
      showToast(`实时截图已保存: outputs/screenshots/${r.filename}`);
    } catch (e) { showToast(e.message); }
  });
  $("btnLiveExportCsv").addEventListener("click", () => {
    window.location.href = "/api/live/export_csv";
  });

  // Benchmark sequence selector
  document.querySelectorAll("#benchSeqPills .pill").forEach((p) => {
    p.addEventListener("click", () => renderBenchmarkForSeq(p.dataset.seq));
  });

  refreshSystemInfo();
  loadBenchmarkDashboard();
});
