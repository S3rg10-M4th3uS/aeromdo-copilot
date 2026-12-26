(function () {
  "use strict";

  const INTENT_LABELS = {
    database_query: "Banco MDO",
    surrogate_prediction: "Surrogate XGBoost",
    single_simulation: "Simulação Física",
    batch_optimization: "PSO Multifidelidade",
    documentation_rag: "Documentação RAG",
    out_of_scope: "Fora de escopo",
  };

  const DEFAULT_AIRCRAFT = {
    architecture: "monoplane",
    x_cg: 0.35,
    gmp: 1,
    b_asa: 2.35,
    cr_asa: 0.60,
    afil_asa: 0.58,
    pr_asa: 0.50,
    inc_asa: 0.0,
    z_asa: 0.20,
    z_asa2: 0.50,
    b_sh: 1.10,
    cr_sh: 0.24,
    afil_sh: 0.65,
    pr_sh: 0.50,
    inc_sh: -1.0,
    x_sh_ba: 1.55,
    z_sh: 0.38,
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatInlineCode(text) {
    const escaped = escapeHtml(text);
    return escaped.replace(/`([^`]+)`/g, "<code>$1</code>");
  }

  function fmt(num, digits = 2) {
    if (typeof num !== "number" || Number.isNaN(num)) return "—";
    return num.toFixed(digits);
  }

  async function apiFetch(url, options = {}) {
    const res = await fetch(url, options);
    const raw = await res.text();
    let payload = null;
    try {
      payload = raw ? JSON.parse(raw) : null;
    } catch (_) {
      payload = null;
    }

    if (!res.ok) {
      const detail =
        (payload && (payload.detail || payload.message)) ||
        raw ||
        `Erro HTTP ${res.status}`;
      const message =
        typeof detail === "string" ? detail : JSON.stringify(detail);
      throw new Error(`HTTP ${res.status}: ${message}`);
    }
    return payload;
  }

  function renderJsonInspector(data, label = "Inspecionar resposta JSON") {
    return `
      <details class="json-inspector">
        <summary>${escapeHtml(label)}</summary>
        <pre>${escapeHtml(JSON.stringify(data, null, 2))}</pre>
      </details>
    `;
  }

  function renderCitations(citations) {
    if (!Array.isArray(citations) || citations.length === 0) return "";
    const cards = citations
      .map((c) => {
        const reqs = Array.isArray(c.requirement_ids)
          ? c.requirement_ids
              .map((r) => `<span class="badge badge-accent mono">${escapeHtml(r)}</span>`)
              .join("")
          : "";
        return `
          <article class="citation-card">
            <div class="citation-header">
              <div>
                <span class="badge mono">Pág. ${escapeHtml(c.page)}</span>
                <span class="citation-section">${escapeHtml(c.section)}</span>
              </div>
              <div class="citation-reqs">
                ${reqs}
                <span class="badge mono">score ${fmt(c.score, 3)}</span>
              </div>
            </div>
            <p class="citation-excerpt">${escapeHtml(c.excerpt)}</p>
          </article>
        `;
      })
      .join("");

    return `<div class="citations-list">${cards}</div>`;
  }

  function renderKpiGrid(items) {
    return `
      <div class="kpi-grid">
        ${items
          .map(
            (item) => `
            <div class="kpi-box">
              <div class="kpi-label">${escapeHtml(item.label)}</div>
              <div class="kpi-value">
                ${escapeHtml(item.value)}
                ${item.unit ? `<span class="kpi-unit">${escapeHtml(item.unit)}</span>` : ""}
              </div>
            </div>`
          )
          .join("")}
      </div>
    `;
  }

  // ---------------------------------------------------------------------------
  // Theme toggle
  // ---------------------------------------------------------------------------
  function initTheme() {
    const toggle = document.getElementById("theme-toggle");
    const label = document.getElementById("theme-toggle-label");

    function syncLabel() {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      label.textContent = isDark ? "Claro" : "Escuro";
    }

    syncLabel();
    toggle.addEventListener("click", () => {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      const next = isDark ? "light" : "dark";
      if (next === "dark") {
        document.documentElement.setAttribute("data-theme", "dark");
      } else {
        document.documentElement.removeAttribute("data-theme");
      }
      try {
        localStorage.setItem("aeromdo-theme", next);
      } catch (_) {}
      syncLabel();
    });
  }

  // ---------------------------------------------------------------------------
  // Tabs
  // ---------------------------------------------------------------------------
  function initTabs() {
    const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
    const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

    function activate(tabId) {
      tabs.forEach((t) => {
        const active = t.dataset.tab === tabId;
        t.classList.toggle("is-active", active);
        t.setAttribute("aria-selected", active ? "true" : "false");
      });
      panels.forEach((p) => {
        const active = p.id === `panel-${tabId}`;
        p.classList.toggle("is-active", active);
        p.hidden = !active;
      });
    }

    tabs.forEach((t) => {
      t.addEventListener("click", () => activate(t.dataset.tab));
    });
  }

  // ---------------------------------------------------------------------------
  // Health status
  // ---------------------------------------------------------------------------
  async function loadHealth() {
    const dotApi = document.querySelector("#status-api .status-dot");
    const dotDb = document.querySelector("#status-db .status-dot");
    const dotSurr = document.querySelector("#status-surrogate .status-dot");
    const btnSurrogate = document.getElementById("btn-run-surrogate");
    const surrHint = document.getElementById("surrogate-hint");

    try {
      const health = await apiFetch("/health");
      dotApi.dataset.state = health.status === "ok" ? "ready" : "error";
      dotDb.dataset.state = health.database_ready ? "ready" : "unavailable";
      dotSurr.dataset.state = health.surrogate_ready ? "ready" : "unavailable";

      if (!health.surrogate_ready) {
        btnSurrogate.disabled = true;
        btnSurrogate.title = "Bundle XGBoost não encontrado. Execute scripts/build_all.py.";
        surrHint.hidden = false;
      } else {
        btnSurrogate.disabled = false;
        btnSurrogate.title = "";
        surrHint.hidden = true;
      }
    } catch (_) {
      dotApi.dataset.state = "error";
      dotDb.dataset.state = "error";
      dotSurr.dataset.state = "error";
    }
  }

  // ---------------------------------------------------------------------------
  // Assistant tab
  // ---------------------------------------------------------------------------
  function initAssistant() {
    const thread = document.getElementById("chat-thread");
    const emptyStateHtml = document.getElementById("chat-empty").outerHTML;
    const form = document.getElementById("chat-form");
    const input = document.getElementById("chat-input");
    const providerEl = document.getElementById("chat-provider");
    const hitlEl = document.getElementById("chat-hitl");
    const submitBtn = document.getElementById("chat-submit");
    const clearBtn = document.getElementById("chat-clear");

    function removeEmptyState() {
      const empty = document.getElementById("chat-empty");
      if (empty) empty.remove();
    }

    function scrollThread() {
      thread.scrollTop = thread.scrollHeight;
    }

    function renderAgentStructuredBlock(data) {
      const sd = data.structured_data || {};

      if (data.intent === "database_query" && Array.isArray(sd.top_designs)) {
        const stats = renderKpiGrid([
          { label: "Encontrados", value: String(sd.matching_count ?? 0) },
          { label: "Máx. PVOO", value: fmt(sd.max_p_voo, 2) },
          { label: "Máx. MTOW", value: fmt(sd.max_mtow, 2), unit: "kg" },
          { label: "Média PVOO", value: fmt(sd.avg_p_voo, 2) },
        ]);
        const rows = sd.top_designs
          .map(
            (d) => `
            <tr>
              <td>${escapeHtml(d.architecture)}</td>
              <td>${escapeHtml(d.solver)}</td>
              <td class="num">${fmt(d.p_voo, 2)}</td>
              <td class="num">${fmt(d.mtow, 2)}</td>
              <td class="num">${fmt(d.pv, 2)}</td>
              <td class="num">${fmt(d.b_asa, 2)}</td>
              <td class="num">${fmt(d.cr_asa, 2)}</td>
              <td class="num">${fmt((d.me ?? 0) * 100, 1)}%</td>
              <td class="num">${fmt(d.x_dec, 1)}</td>
            </tr>`
          )
          .join("");
        const table = sd.top_designs.length
          ? `
            <div class="table-wrap">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Arq.</th>
                    <th>Solver</th>
                    <th class="num">PVOO</th>
                    <th class="num">MTOW (kg)</th>
                    <th class="num">PV (kg)</th>
                    <th class="num">Bw (m)</th>
                    <th class="num">CRw (m)</th>
                    <th class="num">ME</th>
                    <th class="num">X_dec (m)</th>
                  </tr>
                </thead>
                <tbody>${rows}</tbody>
              </table>
            </div>`
          : "";
        return stats + table;
      }

      if (data.intent === "single_simulation" && sd.outputs && sd.constraints) {
        const o = sd.outputs;
        const c = sd.constraints;
        const badge = c.is_feasible
          ? `<span class="badge badge-ok">Viável (Tabela 4.4)</span>`
          : `<span class="badge badge-err">Inviável: ${escapeHtml((c.violated_constraints || []).join(", "))}</span>`;
        return (
          `<div>${badge}</div>` +
          renderKpiGrid([
            { label: "PVOO", value: fmt(o.p_voo, 2) },
            { label: "MTOW", value: fmt(o.mtow, 2), unit: "kg" },
            { label: "Peso Vazio", value: fmt(o.pv, 2), unit: "kg" },
            { label: "Carga Paga", value: fmt(o.cp, 2), unit: "kg" },
            { label: "Decolagem", value: fmt(o.x_dec, 1), unit: "m" },
            { label: "Margem Estática", value: fmt(c.me * 100, 2), unit: "%" },
          ])
        );
      }

      if (data.intent === "surrogate_prediction" && typeof sd.predicted_p_voo === "number") {
        const probPct = Math.max(0, Math.min(100, (sd.feasibility_probability || 0) * 100));
        return (
          renderKpiGrid([
            { label: "PVOO prev.", value: fmt(sd.predicted_p_voo, 2) },
            { label: "MTOW prev.", value: fmt(sd.predicted_mtow, 2), unit: "kg" },
            { label: "PV prev.", value: fmt(sd.predicted_pv, 2), unit: "kg" },
            { label: "CLmax voo", value: fmt(sd.predicted_cl_max_voo, 3) },
            { label: "Decolagem", value: fmt(sd.predicted_x_dec, 1), unit: "m" },
            { label: "Viabilidade", value: fmt(probPct, 1), unit: "%" },
          ])
        );
      }

      if (data.intent === "batch_optimization" && sd.multifidelity_surrogate_pso) {
        const mf = sd.multifidelity_surrogate_pso;
        const metricTail =
          typeof sd.wall_clock_speedup_x === "number"
            ? { label: "Speedup", value: fmt(sd.wall_clock_speedup_x, 2), unit: "x" }
            : { label: "Tempo", value: fmt((mf.wall_time_ms || 0) / 1000, 2), unit: "s" };
        return renderKpiGrid([
          { label: "Iterações", value: String(sd.n_iterations ?? "—") },
          { label: "Melhor PVOO", value: fmt(mf.best_p_voo, 2) },
          { label: "MTOW", value: fmt(mf.best_mtow, 2), unit: "kg" },
          { label: "Envergadura", value: fmt(mf.best_b_asa, 2), unit: "m" },
          { label: "Redução Física", value: fmt(sd.physics_calls_reduction_pct, 1), unit: "%" },
          metricTail,
        ]);
      }

      return "";
    }

    function buildHitlCard(ticket) {
      const bd = ticket.evaluation_breakdown || {};
      const evalBadges =
        typeof bd.multifidelity_surrogate_pso === "number"
          ? typeof bd.comparison_strategies_total === "number"
            ? `
          <span class="badge mono">multifidelidade: ${escapeHtml(bd.multifidelity_surrogate_pso)}</span>
          <span class="badge mono">comparações: ${escapeHtml(bd.comparison_strategies_total)}</span>
          <span class="badge mono">total: ${escapeHtml(ticket.estimated_evaluations)} avaliações físicas</span>`
            : `
          <span class="badge mono">multifidelidade: ${escapeHtml(bd.multifidelity_surrogate_pso)} avaliações físicas</span>
          <span class="badge mono">equivalente físico: ${escapeHtml(bd.full_physics_equivalent_calls ?? ticket.estimated_evaluations)}</span>`
          : `<span class="badge mono">~${escapeHtml(ticket.estimated_evaluations)} avaliações físicas</span>`;

      const card = document.createElement("div");
      card.className = "hitl-card";
      card.innerHTML = `
        <div class="hitl-header">
          <span class="hitl-title">Aprovação humana pendente</span>
          <span class="badge badge-warn mono">${escapeHtml(ticket.ticket_id)}</span>
        </div>
        <div style="font-size:0.84rem;">${escapeHtml(ticket.reason)}</div>
        <div class="msg-meta">
          <span class="badge mono">${escapeHtml(ticket.tool_name)}</span>
          ${evalBadges}
          <span class="badge mono">${escapeHtml(JSON.stringify(ticket.proposed_arguments))}</span>
        </div>
        <div class="hitl-actions">
          <button type="button" class="btn-primary btn-sm" data-approve-btn>Aprovar e executar PSO</button>
          <span class="hitl-status" style="font-size:0.82rem; color:var(--ink-muted);"></span>
        </div>
        <div data-approve-result></div>
      `;

      const approveBtn = card.querySelector("[data-approve-btn]");
      const statusSpan = card.querySelector(".hitl-status");
      const resultContainer = card.querySelector("[data-approve-result]");

      approveBtn.addEventListener("click", async () => {
        approveBtn.disabled = true;
        statusSpan.innerHTML = `<span class="loading-row"><span class="spinner"></span>Executando PSO multifidelidade...</span>`;
        try {
          const res = await apiFetch(`/agent/approve/${encodeURIComponent(ticket.ticket_id)}`, {
            method: "POST",
          });
          statusSpan.innerHTML = `<span class="badge badge-ok">Aprovado e concluído</span>`;
          const mf = res.result && res.result.multifidelity_surrogate_pso;
          if (mf) {
            resultContainer.innerHTML =
              renderKpiGrid([
                { label: "Iterações", value: String(res.result.n_iterations ?? ticket.proposed_arguments.n_iterations ?? "—") },
                { label: "Melhor PVOO", value: fmt(mf.best_p_voo, 2) },
                { label: "MTOW", value: fmt(mf.best_mtow, 2), unit: "kg" },
                { label: "PV", value: fmt(mf.best_pv, 2), unit: "kg" },
                { label: "Bw", value: fmt(mf.best_b_asa, 2), unit: "m" },
                { label: "Redução Física", value: fmt(res.result.physics_calls_reduction_pct, 1), unit: "%" },
              ]) + renderJsonInspector(res, "Inspecionar resultado PSO");
          } else {
            resultContainer.innerHTML = renderJsonInspector(res, "Inspecionar resultado PSO");
          }
        } catch (err) {
          approveBtn.disabled = false;
          statusSpan.innerHTML = `<span class="badge badge-err">${escapeHtml(err.message)}</span>`;
        }
      });

      return card;
    }

    async function sendMessage(messageText) {
      const trimmed = messageText.trim();
      if (!trimmed) return;

      removeEmptyState();

      const userBubble = document.createElement("div");
      userBubble.className = "msg msg-user";
      userBubble.innerHTML = `<div class="msg-answer">${escapeHtml(trimmed)}</div>`;
      thread.appendChild(userBubble);

      const loadingEl = document.createElement("div");
      loadingEl.className = "msg msg-agent";
      loadingEl.innerHTML = `<span class="loading-row"><span class="spinner"></span>Consultando roteador e ferramentas...</span>`;
      thread.appendChild(loadingEl);
      scrollThread();

      submitBtn.disabled = true;
      try {
        const data = await apiFetch("/agent/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: trimmed,
            provider: providerEl.value,
            require_human_approval_for_batch: hitlEl.checked,
          }),
        });

        const intentLabel = INTENT_LABELS[data.intent] || data.intent;
        const toolsHtml = Array.isArray(data.tool_calls)
          ? data.tool_calls
              .map(
                (t) =>
                  `<span class="badge mono">${escapeHtml(t.tool_name)} (${fmt(t.latency_ms, 1)} ms)</span>`
              )
              .join("")
          : "";

        loadingEl.className = `msg msg-agent${data.abstained ? " is-abstained" : ""}`;
        loadingEl.innerHTML = `
          <div class="msg-meta">
            <span class="badge badge-accent">${escapeHtml(intentLabel)}</span>
            <span class="badge mono">${escapeHtml(data.provider_used)}</span>
            <span class="badge mono">${fmt(data.total_latency_ms, 0)} ms</span>
            ${toolsHtml}
          </div>
          <p class="msg-answer">${formatInlineCode(data.answer)}</p>
          ${renderAgentStructuredBlock(data)}
          ${renderCitations(data.citations)}
          <div data-hitl-slot></div>
          ${renderJsonInspector(data)}
        `;

        if (data.approval_ticket && data.approval_ticket.status === "pending") {
          loadingEl
            .querySelector("[data-hitl-slot]")
            .appendChild(buildHitlCard(data.approval_ticket));
        }
      } catch (err) {
        loadingEl.className = "msg msg-agent is-error";
        loadingEl.innerHTML = `
          <div class="msg-meta">
            <span class="badge badge-err">Falha na requisição</span>
          </div>
          <p class="msg-answer">${escapeHtml(err.message)}</p>
        `;
      } finally {
        submitBtn.disabled = false;
        scrollThread();
      }
    }

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const text = input.value;
      if (!text.trim()) return;
      input.value = "";
      sendMessage(text);
    });

    input.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        form.requestSubmit();
      }
    });

    clearBtn.addEventListener("click", () => {
      thread.innerHTML = emptyStateHtml;
      bindPromptChips();
    });

    function bindPromptChips() {
      thread.querySelectorAll("[data-prompt]").forEach((btn) => {
        btn.addEventListener("click", () => {
          sendMessage(btn.dataset.prompt || "");
        });
      });
    }

    bindPromptChips();
  }

  // ---------------------------------------------------------------------------
  // Simulator & Surrogate tab
  // ---------------------------------------------------------------------------
  function initSimulator() {
    const form = document.getElementById("sim-form");
    const archEl = document.getElementById("inp-architecture");
    const fieldZAsa2 = document.getElementById("field-z-asa2");
    const inpZAsa2 = document.getElementById("inp-z-asa2");
    const btnPhysics = document.getElementById("btn-run-physics");
    const btnSurrogate = document.getElementById("btn-run-surrogate");
    const btnReset = document.getElementById("sim-reset");
    const resultsEl = document.getElementById("sim-results");

    function syncBiplaneField() {
      const isBiplane = archEl.value === "biplane";
      fieldZAsa2.hidden = !isBiplane;
      inpZAsa2.disabled = !isBiplane;
    }

    function readPayload() {
      const fd = new FormData(form);
      const payload = {
        architecture: String(fd.get("architecture") || "monoplane"),
        x_cg: parseFloat(fd.get("x_cg")),
        gmp: parseInt(fd.get("gmp"), 10),
        b_asa: parseFloat(fd.get("b_asa")),
        cr_asa: parseFloat(fd.get("cr_asa")),
        afil_asa: parseFloat(fd.get("afil_asa")),
        pr_asa: parseFloat(fd.get("pr_asa")),
        inc_asa: parseFloat(fd.get("inc_asa")),
        z_asa: parseFloat(fd.get("z_asa")),
        z_asa2: null,
        b_sh: parseFloat(fd.get("b_sh")),
        cr_sh: parseFloat(fd.get("cr_sh")),
        afil_sh: parseFloat(fd.get("afil_sh")),
        pr_sh: parseFloat(fd.get("pr_sh")),
        inc_sh: parseFloat(fd.get("inc_sh")),
        x_sh_ba: parseFloat(fd.get("x_sh_ba")),
        z_sh: parseFloat(fd.get("z_sh")),
      };
      if (payload.architecture === "biplane") {
        payload.z_asa2 = parseFloat(fd.get("z_asa2"));
      }
      return payload;
    }

    function renderSimulationResult(res) {
      const o = res.outputs;
      const c = res.constraints;
      const feasibilityBadge = c.is_feasible
        ? `<span class="badge badge-ok">100% Viável</span>`
        : `<span class="badge badge-err">Inviável (${escapeHtml((c.violated_constraints || []).join(", "))})</span>`;

      const kpis = renderKpiGrid([
        { label: "PVOO", value: fmt(o.p_voo, 2) },
        { label: "MTOW", value: fmt(o.mtow, 2), unit: "kg" },
        { label: "Peso Vazio", value: fmt(o.pv, 2), unit: "kg" },
        { label: "Carga Paga", value: fmt(o.cp, 2), unit: "kg" },
        { label: "Efic. Estrut. (EE)", value: fmt(o.ee, 2) },
        { label: "Decolagem (X_dec)", value: fmt(o.x_dec, 1), unit: "m" },
        { label: "Vel. Rot. (V_dec)", value: fmt(o.v_dec, 2), unit: "m/s" },
        { label: "CLmax Voo", value: fmt(o.cl_max_voo, 3) },
        { label: "CLmax Solo", value: fmt(o.cl_max_solo, 3) },
        { label: "CD Cruzeiro", value: fmt(o.cd_voo_cruise, 4) },
        { label: "Área Asa (S)", value: fmt(o.s_asa, 3), unit: "m²" },
        { label: "Carga Alar (W/S)", value: fmt(o.wing_loading, 2), unit: "kg/m²" },
      ]);

      const checks = [
        { code: "AR_ASA", label: "Alongamento da asa", val: fmt(c.ar_asa, 2), rule: "≥ 4.10", ok: c.ar_asa >= 4.1 },
        { code: "AR_SH", label: "Alongamento da EH", val: fmt(c.ar_sh, 2), rule: "≥ 4.10", ok: c.ar_sh >= 4.1 },
        { code: "CM_0", label: "Momento de arfagem nulo", val: fmt(c.cm_0, 4), rule: "≥ 0.00", ok: c.cm_0 >= 0.0 },
        { code: "CM_A", label: "Derivada de estabilidade", val: fmt(c.cm_a, 4), rule: "< 0.00", ok: c.cm_a < 0.0 },
        { code: "ME", label: "Margem estática", val: `${fmt(c.me * 100, 2)}%`, rule: "≥ 2.00%", ok: c.me >= 0.02 },
        { code: "H_TOTAL", label: "Altura total", val: `${fmt(c.h_total, 2)} m`, rule: "≤ 0.90 m", ok: c.h_total <= 0.9 },
        { code: "B_ASA", label: "Envergadura máxima", val: `${fmt(c.b_asa, 2)} m`, rule: "≤ 4.00 m", ok: c.b_asa <= 4.0 },
        { code: "X_DEC", label: "Corrida de decolagem", val: `${fmt(c.x_dec, 1)} m`, rule: "≤ 55.0 m", ok: c.x_dec <= 55.0 },
      ];

      const rows = checks
        .map(
          (row) => `
          <tr>
            <td class="mono">${escapeHtml(row.code)}</td>
            <td>${escapeHtml(row.label)}</td>
            <td class="num">${escapeHtml(row.val)}</td>
            <td class="num">${escapeHtml(row.rule)}</td>
            <td>
              <span class="badge ${row.ok ? "badge-ok" : "badge-err"}">
                ${row.ok ? "OK" : "Violado"}
              </span>
            </td>
          </tr>`
        )
        .join("");

      resultsEl.innerHTML = `
        <div class="result-header">
          <div>
            <h2 class="card-title">Resultado da Simulação Física</h2>
            <p class="card-subtitle">Solver <code class="mono">${escapeHtml(res.solver)}</code> em ${fmt(res.execution_time_ms, 1)} ms</p>
          </div>
          ${feasibilityBadge}
        </div>
        ${kpis}
        <div>
          <div class="section-heading">Verificação de Restrições (Tabela 4.4)</div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Código</th>
                  <th>Critério</th>
                  <th class="num">Valor</th>
                  <th class="num">Limite</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </div>
        ${renderJsonInspector(res)}
      `;
    }

    function renderSurrogateResult(pred) {
      const probPct = Math.max(0, Math.min(100, (pred.feasibility_probability || 0) * 100));
      const badge = pred.is_likely_feasible
        ? `<span class="badge badge-ok">Provavelmente Viável</span>`
        : `<span class="badge badge-warn">Risco de Inviabilidade</span>`;

      const kpis = renderKpiGrid([
        { label: "PVOO prev.", value: fmt(pred.predicted_p_voo, 2) },
        { label: "MTOW prev.", value: fmt(pred.predicted_mtow, 2), unit: "kg" },
        { label: "Peso Vazio prev.", value: fmt(pred.predicted_pv, 2), unit: "kg" },
        { label: "CLmax Voo", value: fmt(pred.predicted_cl_max_voo, 3) },
        { label: "Decolagem", value: fmt(pred.predicted_x_dec, 1), unit: "m" },
        { label: "Margem Estática", value: fmt((pred.predicted_me || 0) * 100, 2), unit: "%" },
        { label: "CM_0 prev.", value: fmt(pred.predicted_cm_0, 4) },
        { label: "CM_alpha prev.", value: fmt(pred.predicted_cm_a, 4) },
      ]);

      resultsEl.innerHTML = `
        <div class="result-header">
          <div>
            <h2 class="card-title">Predição do Metamodelo Surrogate</h2>
            <p class="card-subtitle">Target <code class="mono">${escapeHtml(pred.solver_target)}</code> · inferência em ${fmt(pred.inference_time_ms, 2)} ms</p>
          </div>
          ${badge}
        </div>
        ${kpis}
        <div>
          <div class="section-heading">Probabilidade Calibrada de Viabilidade: ${fmt(probPct, 1)}%</div>
          <div class="prob-bar-track" aria-label="Probabilidade de viabilidade">
            <div class="prob-bar-fill" style="width: ${probPct.toFixed(1)}%"></div>
          </div>
        </div>
        ${renderJsonInspector(pred)}
      `;
    }

    async function runEndpoint(endpoint, isSurrogate) {
      if (!form.reportValidity()) return;
      const payload = readPayload();
      const wasSurrDisabled = btnSurrogate.disabled;
      btnPhysics.disabled = true;
      btnSurrogate.disabled = true;
      resultsEl.innerHTML = `
        <div class="empty-state compact">
          <span class="loading-row"><span class="spinner"></span>Calculando ${isSurrogate ? "predição XGBoost" : "simulação física"}...</span>
        </div>
      `;

      try {
        const res = await apiFetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (isSurrogate) {
          renderSurrogateResult(res);
        } else {
          renderSimulationResult(res);
        }
      } catch (err) {
        resultsEl.innerHTML = `
          <div class="msg msg-agent is-error">
            <div class="msg-meta"><span class="badge badge-err">Erro na execução</span></div>
            <p class="msg-answer">${escapeHtml(err.message)}</p>
          </div>
        `;
      } finally {
        btnPhysics.disabled = false;
        btnSurrogate.disabled = wasSurrDisabled;
      }
    }

    archEl.addEventListener("change", syncBiplaneField);
    syncBiplaneField();

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      runEndpoint("/simulate", false);
    });

    btnSurrogate.addEventListener("click", () => {
      runEndpoint("/surrogate/predict", true);
    });

    btnReset.addEventListener("click", () => {
      Object.entries(DEFAULT_AIRCRAFT).forEach(([key, val]) => {
        const field = form.elements.namedItem(key);
        if (field) field.value = String(val);
      });
      syncBiplaneField();
    });
  }

  // ---------------------------------------------------------------------------
  // Documentation RAG tab
  // ---------------------------------------------------------------------------
  function initRag() {
    const form = document.getElementById("rag-form");
    const queryEl = document.getElementById("rag-query");
    const topKEl = document.getElementById("rag-topk");
    const submitBtn = document.getElementById("rag-submit");
    const outputEl = document.getElementById("rag-output");

    async function runSearch(queryText) {
      const q = queryText.trim();
      if (!q) return;
      queryEl.value = q;

      submitBtn.disabled = true;
      outputEl.innerHTML = `<span class="loading-row"><span class="spinner"></span>Consultando índice híbrido TF-IDF...</span>`;

      try {
        const params = new URLSearchParams({
          q,
          top_k: topKEl.value || "5",
        });
        const data = await apiFetch(`/rag/search?${params.toString()}`);
        const confPct = fmt((data.confidence || 0) * 100, 1);
        const statusBadge = data.abstained
          ? `<span class="badge badge-warn">Abstenção (evidência insuficiente)</span>`
          : `<span class="badge badge-ok">Confiança ${confPct}%</span>`;

        outputEl.innerHTML = `
          <div class="rag-answer-box${data.abstained ? " is-abstained" : ""}">
            <div class="msg-meta" style="margin-bottom:8px;">
              ${statusBadge}
              <span class="badge mono">${escapeHtml((data.citations || []).length)} citações</span>
            </div>
            <p class="msg-answer">${formatInlineCode(data.answer)}</p>
          </div>
          ${renderCitations(data.citations)}
          ${renderJsonInspector(data)}
        `;
      } catch (err) {
        outputEl.innerHTML = `
          <div class="msg msg-agent is-error">
            <div class="msg-meta"><span class="badge badge-err">Erro na consulta RAG</span></div>
            <p class="msg-answer">${escapeHtml(err.message)}</p>
          </div>
        `;
      } finally {
        submitBtn.disabled = false;
      }
    }

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      runSearch(queryEl.value);
    });

    document.querySelectorAll("[data-rag-query]").forEach((btn) => {
      btn.addEventListener("click", () => {
        runSearch(btn.dataset.ragQuery || "");
      });
    });
  }

  // ---------------------------------------------------------------------------
  // Bootstrap
  // ---------------------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initTabs();
    initAssistant();
    initSimulator();
    initRag();
    loadHealth();
  });
})();
