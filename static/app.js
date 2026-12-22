"use strict";

const state = {
  presets: [],
  generatedCandidates: [],
};

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function apiPost(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const json = await res.json();
  if (!res.ok || !json.ok) {
    throw new Error(json.error || `请求失败 (${res.status})`);
  }
  return json;
}

/* 绘制六维成药窗口 SVG 雷达图 */
function buildRadarSvg(radarObj) {
  const entries = Object.entries(radarObj || {});
  if (!entries.length) return "";
  const size = 230;
  const cx = size / 2;
  const cy = size / 2;
  const radius = 74;
  const count = entries.length;

  const angleFor = (i) => -Math.PI / 2 + (i * 2 * Math.PI) / count;
  const pointFor = (i, norm) => {
    const a = angleFor(i);
    const r = radius * norm;
    return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  };

  let gridSvg = "";
  [0.33, 0.66, 1.0].forEach((lvl) => {
    const pts = entries.map((_, i) => pointFor(i, lvl).join(",")).join(" ");
    gridSvg += `<polygon points="${pts}" fill="none" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="${lvl < 1 ? "2,2" : ""}" />`;
  });

  let axesSvg = "";
  let labelsSvg = "";
  entries.forEach(([label, val], i) => {
    const [x, y] = pointFor(i, 1.0);
    axesSvg += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="#e2e8f0" stroke-width="1" />`;
    const [lx, ly] = pointFor(i, 1.24);
    const shortLabel = label.split(" ")[0];
    labelsSvg += `<text x="${lx}" y="${ly}" text-anchor="middle" dominant-baseline="middle" font-size="10.5" fill="#475569" font-weight="600">${escapeHtml(shortLabel)} (${Math.round(val)})</text>`;
  });

  const dataPts = entries
    .map(([, val], i) => pointFor(i, Math.max(0.08, Math.min(1, val / 100))).join(","))
    .join(" ");

  return `<svg viewBox="0 0 ${size} ${size}" width="${size}" height="${size}" role="img" aria-label="成药性雷达图">
    ${gridSvg}
    ${axesSvg}
    <polygon points="${dataPts}" fill="rgba(15, 118, 110, 0.22)" stroke="#0f766e" stroke-width="2" />
    ${labelsSvg}
  </svg>`;
}

function renderCvBadges(cvMetrics, openadmetReport) {
  const box = $("cvBadges");
  if (!cvMetrics) return;
  const items = [];
  if (openadmetReport && openadmetReport.endpoints) {
    const ep = openadmetReport.endpoints;
    const d3a4 = ep.CYP3A4?.delta_spearman_rho ? ` (+${ep.CYP3A4.delta_spearman_rho})` : "";
    items.push(`<span class="badge badge-ok">🚀 v2.0 异构融合盲测实绩 (750独立分子): CYP3A4 ρ=${ep.CYP3A4?.blind_spearman_rho}${d3a4} · CYP2C9 ρ=${ep.CYP2C9?.blind_spearman_rho} · CYP1A2 ρ=${ep.CYP1A2?.blind_spearman_rho}</span>`);
    if (ep.KSOL && ep.HLM_CLint) {
      items.push(`<span class="badge badge-ok">🧬 ExpansionRx 药代6赛道 (5-Fold CV): LogD ρ=${ep.LogD?.cv5_spearman_rho} · 溶解度KSOL ρ=${ep.KSOL?.cv5_spearman_rho} · 人肝清除HLM ρ=${ep.HLM_CLint?.cv5_spearman_rho}</span>`);
    }
  } else if (cvMetrics.cyp3a4_pic50) {
    const m = cvMetrics.cyp3a4_pic50;
    items.push(`<span class="badge badge-info">CYP3A4 代谢模型 (${m.cv_folds}-Fold CV): MAE=${m.mae} · Spearman ρ=${m.spearman_rho}</span>`);
  }
  if (cvMetrics.kinase_pic50) {
    const m = cvMetrics.kinase_pic50;
    items.push(`<span class="badge badge-info">激酶靶点示范 (${m.cv_folds}-Fold CV): MAE=${m.mae} · Spearman ρ=${m.spearman_rho}</span>`);
  }
  if (cvMetrics.custom_target) {
    const m = cvMetrics.custom_target;
    items.push(`<span class="badge badge-ok">已激活自定义重训端点 (${m.n_samples}样本): MAE=${m.mae} · R²=${m.r2} · Spearman ρ=${m.spearman_rho}</span>`);
  }
  box.innerHTML = items.join("");
}

/* Tab 切换 */
function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
    });
  });
}

function switchToTab(tabName) {
  const targetBtn = document.querySelector(`.tab-btn[data-tab="${tabName}"]`);
  if (targetBtn) targetBtn.click();
}

/* 单分子深度透视 */
async function analyzeCurrentSmiles() {
  const btn = $("analyzeBtn");
  const smiles = $("smilesInput").value.trim();
  if (!smiles) return;

  btn.disabled = true;
  btn.textContent = "计算中...";
  try {
    const { data } = await apiPost("/api/analyze", { smiles });
    $("molFormula").textContent = data.formula;
    $("molSvgBox").innerHTML = data.svg;
    $("molRadarBox").innerHTML = buildRadarSvg(data.radar);
    $("canonicalSmiles").textContent = data.canonical_smiles;
    $("murckoSmiles").textContent = data.scaffold.murcko_smiles;

    const novelBadge = $("novelScaffoldBadge");
    if (data.scaffold.is_novel_vs_benchmark) {
      novelBadge.className = "badge badge-ok";
      novelBadge.textContent = "新颖母核 (不在基准库中)";
    } else {
      novelBadge.className = "badge badge-info";
      novelBadge.textContent = "已知药物常见母核";
    }

    $("nearestDrugInfo").textContent = `${data.similarity.nearest_drug} (相似度 ${data.similarity.tanimoto_similarity})`;

    const cacheBadge = $("cacheEligibleBadge");
    if (data.rules.cache_eligible) {
      cacheBadge.className = "badge badge-ok";
      cacheBadge.textContent = "✓ 符合 CACHE 盲测初筛门槛";
    } else {
      cacheBadge.className = "badge badge-danger";
      cacheBadge.textContent = "✕ 不建议直接提交 CACHE (含违例)";
    }

    $("kpiMpo").textContent = data.predictions.mpo_score;
    $("kpiTarget").textContent = data.predictions.kinase_pic50.value;
    $("kpiTargetStd").textContent = `森林树不确定性 ±${data.predictions.kinase_pic50.std}`;
    $("kpiCyp").textContent = data.predictions.cyp3a4_pic50.value;
    $("kpiCypRisk").textContent = `${data.predictions.cyp3a4_pic50.risk_level} (±${data.predictions.cyp3a4_pic50.std})`;
    $("kpiQed").textContent = data.properties.qed;
    $("kpiEsol").textContent = `ESOL 水溶性 LogS: ${data.properties.esol_logs}`;

    const cypPanelBanner = $("cypPanelBanner");
    if (data.predictions.cyp_panel && Object.keys(data.predictions.cyp_panel).length > 0) {
      const cp = data.predictions.cyp_panel;
      const parts = Object.entries(cp).map(([iso, obj]) => `${iso}: ${obj.value} (±${obj.std})`);
      cypPanelBanner.classList.remove("hidden");
      cypPanelBanner.textContent = `OpenADMET 四大代谢酶抑制 (pIC50, 异构融合) ▸ ${parts.join("  |  ")}`;
    } else {
      cypPanelBanner.classList.add("hidden");
    }

    const expBox = $("expansionPanelBox");
    if (expBox) {
      const ep = data.predictions.expansion_panel || {};
      const entries = Object.values(ep);
      if (entries.length > 0) {
        expBox.innerHTML = entries
          .map(
            (item) =>
              `<div class="prop-cell" style="border:1px solid #bae6fd;background:#f0f9ff;"><span class="muted">${escapeHtml(item.label)}</span><strong>${item.value} ${escapeHtml(item.unit)}</strong><span class="muted">集成不确定性 ±${item.std}</span></div>`
          )
          .join("");
      } else {
        expBox.innerHTML = "";
      }
    }

    const customBanner = $("customPredBanner");
    if (data.predictions.custom_target) {
      customBanner.classList.remove("hidden");
      customBanner.textContent = `自定义赛事重训端点预测值: ${data.predictions.custom_target.value} (±${data.predictions.custom_target.std})`;
    } else {
      customBanner.classList.add("hidden");
    }

    const alertPanel = $("alertPanel");
    if (data.alerts.pains_clean && data.alerts.brenk_clean) {
      alertPanel.className = "alert-panel alert-clean";
      alertPanel.innerHTML = `<strong>✓ PAINS & Brenk 结构毒性排雷通过：</strong>未检出泛测定干扰假阳性基团或高反应性毒性片段。`;
    } else if (!data.alerts.pains_clean) {
      alertPanel.className = "alert-panel alert-dirty";
      alertPanel.innerHTML = `<strong>⚠️ 严重警告 · 命中 PAINS 假阳性结构 (${escapeHtml(data.alerts.pains_alerts.join(", "))})：</strong>此类分子在生化测定中会产生非特异性假阳性，CACHE Challenge 等赛事会直接一票否决！`;
    } else {
      alertPanel.className = "alert-panel alert-clean";
      alertPanel.innerHTML = `<strong>✓ PAINS 假阳性检查通过</strong>（提示：含 ${escapeHtml(data.alerts.brenk_alerts.join(", "))} 基团，诸如共价弹头迈克尔受体在靶向药中常见，请结合靶点机制评估）。`;
    }

    const p = data.properties;
    const r = data.rules;
    $("propTable").innerHTML = [
      ["分子量 (MW)", `${p.mw} Da`, p.mw <= 500 ? "≤500 合规" : ">500 偏大"],
      ["脂水分配 (cLogP)", p.logp, p.logp <= 5 ? "≤5 合规" : ">5 偏疏水"],
      ["极性表面积 (TPSA)", `${p.tpsa} Å²`, p.tpsa <= 140 ? "利于跨膜吸收" : ">140 渗透受限"],
      ["氢键供体 / 受体", `${p.hbd} / ${p.hba}`, r.ro5_pass ? `Ro5 违例 ${r.ro5_violations} 项 (通过)` : `Ro5 违例 ${r.ro5_violations} 项`],
      ["可旋转键 / 芳香环", `${p.rotatable_bonds} / ${p.aromatic_rings}`, r.veber_pass ? "Veber 口服规则通过" : "柔性或极性偏高"],
      ["碳饱和度 Fsp3 / 血脑屏障", `${p.fraction_csp3}`, r.bbb_permeant_likely ? "具备入脑潜能 (BBB+)" : "外周分布为主"],
    ]
      .map(
        ([k, v, note]) =>
          `<div class="prop-cell"><span class="muted">${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong><span class="muted">${escapeHtml(note)}</span></div>`
      )
      .join("");
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "立即深度计算";
  }
}

/* Tab 2: BRICS 从头分子生成 */
async function runBricsGeneration() {
  const btn = $("generateBtn");
  const pushBtn = $("pushGeneratedToScreenBtn");
  const seeds = $("seedTextarea")
    .value.split("\n")
    .map((s) => s.trim())
    .filter(Boolean);

  if (!seeds.length) return;
  btn.disabled = true;
  btn.textContent = "正在拆解药效团并重组...";
  try {
    const { data } = await apiPost("/api/generate", { seeds, max_outputs: 9 });
    state.generatedCandidates = data.candidates || [];
    $("genSummaryText").textContent = `从 ${data.seed_count} 个种子拆解出 ${data.fragment_count} 个 BRICS 合成片段，筛选出 Top ${data.generated_count} 个无 PAINS 新衍生分子`;
    pushBtn.disabled = state.generatedCandidates.length === 0;

    $("generatedGrid").innerHTML = state.generatedCandidates
      .map(
        (c) => `<div class="mol-card">
          <div class="flex-wrap-gap">
            <strong>#${c.rank} ${escapeHtml(c.name)}</strong>
            <span class="badge badge-ok">MPO ${c.predictions.mpo_score}</span>
          </div>
          <div class="mol-card-svg">${c.svg}</div>
          <code class="code-wrap">${escapeHtml(c.canonical_smiles)}</code>
          <div class="mol-card-meta">
            <span>靶点 pIC50: <strong>${c.predictions.kinase_pic50.value}</strong></span>
            <span>CYP3A4: <strong>${c.predictions.cyp3a4_pic50.value}</strong></span>
            <span>QED: <strong>${c.properties.qed}</strong></span>
            <span>母核: <strong>${c.scaffold.is_novel_vs_benchmark ? "新颖母核" : "已知母核"}</strong></span>
          </div>
          <button class="btn btn-ghost inspect-gen-btn" data-smiles="${escapeHtml(c.canonical_smiles)}">送入透视台查看详情</button>
        </div>`
      )
      .join("");

    document.querySelectorAll(".inspect-gen-btn").forEach((b) => {
      b.addEventListener("click", () => {
        $("smilesInput").value = b.dataset.smiles;
        switchToTab("inspector");
        analyzeCurrentSmiles();
      });
    });
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "运行 BRICS 重组生成新分子";
  }
}

/* Tab 3: 解析批量输入 */
function parseBatchInput() {
  return $("batchScreenTextarea")
    .value.split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line, idx) => {
      if (line.includes(",")) {
        const [name, ...rest] = line.split(",");
        return { name: name.trim(), smiles: rest.join(",").trim() };
      }
      return { name: `Mol-${idx + 1}`, smiles: line };
    });
}

async function runBatchScreening() {
  const btn = $("runBatchBtn");
  const items = parseBatchInput();
  if (!items.length) return;

  btn.disabled = true;
  btn.textContent = "批量计算中...";
  try {
    const { data } = await apiPost("/api/screen", { items, include_svg: false });
    $("batchCountInfo").textContent = `共评估 ${data.length} 个化合物（按综合成药指数 MPO 降序排列）`;
    const tbody = $("batchResultTable").querySelector("tbody");
    tbody.innerHTML = data
      .map((row) => {
        if (row.error) {
          return `<tr class="row-pains"><td>-</td><td>${escapeHtml(row.name)}</td><td colspan="9" style="color:#b91c1c;">解析错误: ${escapeHtml(row.error)}</td></tr>`;
        }
        const painsClean = row.alerts.pains_clean;
        const customVal = row.predictions.custom_target ? `${row.predictions.custom_target.value} (±${row.predictions.custom_target.std})` : "未启用";
        return `<tr class="${painsClean ? "" : "row-pains"}">
          <td><strong>#${row.rank}</strong></td>
          <td>${escapeHtml(row.name)}</td>
          <td><strong>${row.predictions.mpo_score}</strong></td>
          <td>${row.predictions.kinase_pic50.value} <span class="muted">±${row.predictions.kinase_pic50.std}</span></td>
          <td>${row.predictions.cyp3a4_pic50.value} <span class="badge ${row.predictions.cyp3a4_pic50.value >= 6 ? "badge-warn" : "badge-ok"}">${escapeHtml(row.predictions.cyp3a4_pic50.risk_level)}</span></td>
          <td>${escapeHtml(customVal)}</td>
          <td>${row.properties.qed}</td>
          <td>${row.properties.esol_logs}</td>
          <td>${painsClean ? '<span class="badge badge-ok">洁净通过</span>' : '<span class="badge badge-danger">PAINS 淘汰</span>'}</td>
          <td>${row.scaffold.is_novel_vs_benchmark ? '<span class="badge badge-ok">新颖</span>' : '<span class="muted">已知</span>'}</td>
          <td><button class="btn btn-ghost btn-sm-inspect" style="padding:0.25rem 0.6rem;font-size:0.78rem;" data-smiles="${escapeHtml(row.canonical_smiles)}">透视</button></td>
        </tr>`;
      })
      .join("");

    tbody.querySelectorAll(".btn-sm-inspect").forEach((b) => {
      b.addEventListener("click", () => {
        $("smilesInput").value = b.dataset.smiles;
        switchToTab("inspector");
        analyzeCurrentSmiles();
      });
    });
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "运行批量筛选与排雷";
  }
}

async function downloadExportCsv(format) {
  const items = parseBatchInput();
  if (!items.length) return;
  const res = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ items, format }),
  });
  if (!res.ok) {
    alert("导出失败");
    return;
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = format === "openadmet" ? "openadmet_submission.csv" : "cache_challenge_hits.csv";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/* 在线重训 CSV */
async function trainFromCsv() {
  const btn = $("trainCsvBtn");
  const csvText = $("trainCsvTextarea").value.trim();
  if (!csvText) {
    alert("请先填入或导入 CSV 数据（可点击「填入示例训练集」体验）");
    return;
  }
  btn.disabled = true;
  btn.textContent = "交叉验证重训中...";
  try {
    const res = await apiPost("/api/train_csv", {
      csv_text: csvText,
      smiles_col: $("csvSmilesCol").value.trim(),
      target_col: $("csvTargetCol").value.trim(),
    });
    const m = res.data.metrics;
    $("trainSourceLabel").textContent = res.data.training_source;
    renderCvBadges(res.cv_metrics);
    $("trainMetricsOutput").innerHTML = `<div class="alert-panel alert-clean">
      <strong>✓ 在线重训完成 (${escapeHtml(res.data.endpoint_name)})：</strong>
      共解析 ${m.n_samples} 条有效分子 · ${m.cv_folds}-Fold 交叉验证 <strong>MAE = ${m.mae}</strong> · <strong>R² = ${m.r2}</strong> · <strong>Spearman ρ = ${m.spearman_rho}</strong>。现在去「分子透视」或右侧「批量筛选」即可看到该新端点的预测结果！
    </div>`;
    await runBatchScreening();
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "执行 5-Fold 交叉验证重训";
  }
}

async function bootstrap() {
  initTabs();

  $("analyzeBtn").addEventListener("click", analyzeCurrentSmiles);
  $("smilesInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") analyzeCurrentSmiles();
  });

  $("generateBtn").addEventListener("click", runBricsGeneration);
  $("pushGeneratedToScreenBtn").addEventListener("click", () => {
    if (!state.generatedCandidates.length) return;
    const lines = state.generatedCandidates.map((c) => `${c.name},${c.canonical_smiles}`);
    $("batchScreenTextarea").value = lines.join("\n") + "\n" + $("batchScreenTextarea").value;
    switchToTab("pipeline");
    runBatchScreening();
  });

  $("runBatchBtn").addEventListener("click", runBatchScreening);
  $("exportCacheBtn").addEventListener("click", () => downloadExportCsv("cache"));
  $("exportOpenAdmetBtn").addEventListener("click", () => downloadExportCsv("openadmet"));
  $("trainCsvBtn").addEventListener("click", trainFromCsv);

  if ($("loadRealBlindSampleBtn")) {
    $("loadRealBlindSampleBtn").addEventListener("click", async () => {
      try {
        const res = await fetch("/api/openadmet_blind_sample");
        const json = await res.json();
        if (json.ok && json.sample_lines?.length) {
          $("batchScreenTextarea").value = json.sample_lines.join("\n");
          await runBatchScreening();
        }
      } catch (err) {
        alert("读取本地盲测样本失败: " + err.message);
      }
    });
  }

  $("csvFileInput").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    $("trainCsvTextarea").value = text;
    const firstLine = text.split(/\r?\n/)[0] || "";
    const cols = firstLine.split(",").map((s) => s.trim());
    if (cols.length >= 2) {
      $("csvSmilesCol").value = cols[0];
      $("csvTargetCol").value = cols[1];
    }
  });

  try {
    const res = await fetch("/api/status");
    const status = await res.json();
    if (status.ok) {
      $("engineStatusPill").textContent = status.openadmet_report
        ? "RDKit 在线 · OpenADMET 4,905 真题模型已挂载"
        : `RDKit 引擎在线 · 基准库 ${status.benchmark_size} 药物`;
      $("trainSourceLabel").textContent = status.training_source;
      renderCvBadges(status.cv_metrics, status.openadmet_report);
      if (status.openadmet_report && $("openadmetSummaryLine")) {
        const r = status.openadmet_report;
        $("openadmetSummaryLine").textContent =
          `基于 4,905 个真实湿实验分子训练完毕；在 750 个官方盲测分子中自动拦截了 ${r.blind_pains_flagged} 个 PAINS 假阳性分子，独立揭盲实测 CYP3A4 Spearman ρ = ${r.endpoints?.CYP3A4?.blind_spearman_rho} (MAE = ${r.endpoints?.CYP3A4?.blind_mae})、CYP2C9 ρ = ${r.endpoints?.CYP2C9?.blind_spearman_rho}。`;
      }
      state.presets = status.presets || [];

      $("presetButtons").innerHTML = state.presets
        .slice(0, 8)
        .concat(state.presets.slice(-1))
        .map((p) => {
          const isPains = p.category.includes("PAINS");
          const shortName = p.name.split(" ")[0];
          return `<button class="preset-chip ${isPains ? "pains-chip" : ""}" data-smiles="${escapeHtml(p.smiles)}" title="${escapeHtml(p.name)}">${escapeHtml(isPains ? "⚠️ PAINS假阳性陷阱演示" : shortName + " · " + p.category)}</button>`;
        })
        .join("");

      document.querySelectorAll(".preset-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
          $("smilesInput").value = chip.dataset.smiles;
          analyzeCurrentSmiles();
        });
      });

      $("loadDemoCsvBtn").addEventListener("click", () => {
        const rows = ["smiles,pIC50"];
        state.presets.slice(0, 14).forEach((p, idx) => {
          const mockVal = (7.8 - idx * 0.25).toFixed(2);
          rows.push(`${p.smiles},${mockVal}`);
        });
        $("csvSmilesCol").value = "smiles";
        $("csvTargetCol").value = "pIC50";
        $("trainCsvTextarea").value = rows.join("\n");
      });
    }
  } catch (err) {
    $("engineStatusPill").textContent = "本地引擎连接异常";
  }

  await analyzeCurrentSmiles();
  await runBatchScreening();
}

window.addEventListener("DOMContentLoaded", bootstrap);
