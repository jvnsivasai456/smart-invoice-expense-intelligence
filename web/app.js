/* Invoice & Expense Intelligence PWA Client */
(() => {
  const STATE = {
    workspaceId: localStorage.getItem("expenseiq_ws") || "demo",
    personalId: localStorage.getItem("expenseiq_personal_id") || "",
    currency: localStorage.getItem("expenseiq_currency") || "INR",
    usdToInr: parseFloat(localStorage.getItem("expenseiq_rate") || "84.0") || 84.0,
    lastAnalysis: null,
    lineItems: [],
    deferredInstallPrompt: null,
    dashboardData: null,
  };

  if (!STATE.personalId) {
    const rand = Math.random().toString(36).slice(2, 10);
    STATE.personalId = `usr_${rand}`;
    localStorage.setItem("expenseiq_personal_id", STATE.personalId);
  }

  function activeWorkspaceHeader() {
    return STATE.workspaceId === "personal" ? STATE.personalId : STATE.workspaceId;
  }

  async function apiFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});
    headers.set("X-Workspace-Id", activeWorkspaceHeader());
    const resp = await fetch(url, { ...options, headers });
    if (!resp.ok) {
      let msg = `Request failed (${resp.status})`;
      try {
        const err = await resp.json();
        if (err && err.detail) msg = err.detail;
      } catch (_) {}
      throw new Error(msg);
    }
    return resp;
  }

  function fmtMoney(val) {
    const sym = STATE.currency === "INR" ? "₹" : "$";
    const num = Number(val || 0);
    return `${sym}${num.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Service Worker & PWA Install Prompt
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }

  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    STATE.deferredInstallPrompt = e;
    const btn = document.getElementById("installAppBtn");
    if (btn) btn.textContent = "+ Install App";
  });

  function setupTopbarControls() {
    const wsSelect = document.getElementById("workspaceSelect");
    if (STATE.workspaceId === "demo" || STATE.workspaceId === "personal") {
      wsSelect.value = STATE.workspaceId;
    } else {
      const opt = document.createElement("option");
      opt.value = STATE.workspaceId;
      opt.textContent = `Workspace: ${STATE.workspaceId}`;
      wsSelect.insertBefore(opt, wsSelect.querySelector('option[value="custom"]'));
      wsSelect.value = STATE.workspaceId;
    }

    wsSelect.addEventListener("change", () => {
      if (wsSelect.value === "custom") {
        const code = window.prompt("Enter custom workspace ID (3-48 letters/numbers/_/-):", "team-demo");
        if (code && /^[a-zA-Z0-9_-]{3,48}$/.test(code.trim())) {
          const clean = code.trim();
          STATE.workspaceId = clean;
          localStorage.setItem("expenseiq_ws", clean);
          const opt = document.createElement("option");
          opt.value = clean;
          opt.textContent = `Workspace: ${clean}`;
          wsSelect.insertBefore(opt, wsSelect.querySelector('option[value="custom"]'));
          wsSelect.value = clean;
        } else {
          wsSelect.value = STATE.workspaceId;
          return;
        }
      } else {
        STATE.workspaceId = wsSelect.value;
        localStorage.setItem("expenseiq_ws", STATE.workspaceId);
      }
      document.getElementById("chatMessages").innerHTML = "";
      refreshDashboard();
    });

    const currBtn = document.getElementById("currencyToggle");
    const syncCurrBtn = () => {
      currBtn.textContent = STATE.currency === "INR" ? "INR (₹)" : "USD ($)";
    };
    syncCurrBtn();
    currBtn.addEventListener("click", () => {
      STATE.currency = STATE.currency === "INR" ? "USD" : "INR";
      localStorage.setItem("expenseiq_currency", STATE.currency);
      syncCurrBtn();
      refreshDashboard();
    });

    document.getElementById("installAppBtn").addEventListener("click", async () => {
      if (STATE.deferredInstallPrompt) {
        STATE.deferredInstallPrompt.prompt();
        await STATE.deferredInstallPrompt.userChoice;
        STATE.deferredInstallPrompt = null;
        return;
      }
      openModal(
        "Install on Mobile & Desktop",
        `<p><strong>Android (Chrome):</strong> Tap <b>⋮</b> &rarr; <b>Install app</b> or <b>Add to Home screen</b>.</p>
         <p><strong>iPhone / iPad (Safari):</strong> Tap the <b>Share ↑</b> icon &rarr; <b>Add to Home Screen</b>.</p>
         <p><strong>Desktop (Chrome / Edge):</strong> Click the <b>Install icon</b> in the browser address bar.</p>`
      );
    });
  }

  function openModal(title, html) {
    document.getElementById("modalTitle").textContent = title;
    document.getElementById("modalBody").innerHTML = html;
    document.getElementById("modalBackdrop").classList.remove("hidden");
  }
  document.getElementById("closeModalBtn").addEventListener("click", () => {
    document.getElementById("modalBackdrop").classList.add("hidden");
  });

  // Tab Switching (Desktop + Mobile)
  function switchTab(tabName) {
    document.querySelectorAll(".tab-panel").forEach((el) => el.classList.remove("active"));
    document.querySelectorAll(".nav-tab, .mobile-nav-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    const target = document.getElementById(`tab-${tabName}`);
    if (target) target.classList.add("active");
    if (tabName === "analytics" || tabName === "audit") {
      refreshDashboard();
    }
  }
  document.querySelectorAll(".nav-tab, .mobile-nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // TAB 1: Scan & Extract
  async function loadSampleList() {
    try {
      const resp = await apiFetch("/api/samples");
      const data = await resp.json();
      const sel = document.getElementById("sampleSelect");
      sel.innerHTML = (data.samples || [])
        .map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`)
        .join("");
    } catch (_) {}
  }

  async function runReceiptAnalysis({ file = null, sampleName = null }) {
    const loading = document.getElementById("scanLoading");
    const errBox = document.getElementById("scanError");
    const stage = document.getElementById("ocrStageSelect").value;
    loading.classList.remove("hidden");
    errBox.classList.add("hidden");

    try {
      const fd = new FormData();
      if (file) fd.append("file", file);
      if (sampleName) fd.append("sample_name", sampleName);
      fd.append("preprocess_stage", stage);

      const resp = await apiFetch("/api/receipts/analyze", { method: "POST", body: fd });
      const data = await resp.json();
      STATE.lastAnalysis = data;
      populateAnalysisForm(data);
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    } finally {
      loading.classList.add("hidden");
    }
  }

  function populateAnalysisForm(data) {
    document.getElementById("analysisContainer").classList.remove("hidden");
    document.getElementById("previewOriginal").src = data.original_image;
    document.getElementById("previewPreprocessed").src = data.preprocessed_image;
    document.getElementById("previewPrepTitle").textContent =
      `Preprocessed (${data.preprocess_stage}, skew=${data.skew_angle}°)`;

    document.getElementById("scanOcrConf").textContent = `${data.ocr_confidence.toFixed(1)}%`;
    document.getElementById("scanPredCat").textContent = data.predicted_category.toUpperCase();
    document.getElementById("scanMlConf").textContent =
      data.ml_confidence !== null ? `${data.ml_confidence.toFixed(1)}%` : "Rule-based";

    document.getElementById("scanDupWarning").classList.toggle("hidden", !data.is_potential_duplicate);
    document.getElementById("rawOcrBox").textContent = data.ocr_text || "";

    const ext = data.extracted || {};
    document.getElementById("fVendor").value = ext.vendor || "";
    document.getElementById("fCategory").value = data.predicted_category || "other";
    document.getElementById("fDate").value = ext.invoice_date || new Date().toISOString().slice(0, 10);
    document.getElementById("fInvNum").value = ext.invoice_number || "";
    document.getElementById("fSubtotal").value = ext.subtotal ?? "";
    document.getElementById("fTax").value = ext.tax ?? 0;
    document.getElementById("fTotal").value = ext.total ?? 0;
    document.getElementById("fCurrency").value = ext.currency || "USD";
    document.getElementById("fNotes").value = "";
    document.getElementById("saveStatus").textContent = "";

    STATE.lineItems = (ext.items || []).map((it) => ({
      description: it.description || "",
      quantity: it.quantity || 1,
      unit_price: it.unit_price || 0,
      line_total: it.line_total ?? 0,
    }));
    renderLineItems();
  }

  function renderLineItems() {
    const container = document.getElementById("lineItemsContainer");
    if (!STATE.lineItems.length) {
      container.innerHTML = `<p class="muted">No line items yet. Click "+ Add Item" to add one.</p>`;
      return;
    }
    container.innerHTML = STATE.lineItems
      .map(
        (it, idx) => `
      <div class="line-item-row" data-idx="${idx}">
        <input type="text" class="input-control li-desc" placeholder="Description" value="${escapeHtml(it.description)}" />
        <input type="number" step="0.01" min="0.01" class="input-control li-qty" placeholder="Qty" value="${it.quantity}" />
        <input type="number" step="0.01" min="0" class="input-control li-unit" placeholder="Unit" value="${it.unit_price}" />
        <input type="number" step="0.01" min="0" class="input-control li-tot" placeholder="Total" value="${it.line_total ?? 0}" />
        <button type="button" class="btn-danger-outline btn-sm li-del">✕</button>
      </div>`
      )
      .join("");

    container.querySelectorAll(".line-item-row").forEach((row) => {
      const idx = Number(row.dataset.idx);
      row.querySelector(".li-desc").addEventListener("input", (e) => (STATE.lineItems[idx].description = e.target.value));
      row.querySelector(".li-qty").addEventListener("input", (e) => (STATE.lineItems[idx].quantity = parseFloat(e.target.value) || 1));
      row.querySelector(".li-unit").addEventListener("input", (e) => (STATE.lineItems[idx].unit_price = parseFloat(e.target.value) || 0));
      row.querySelector(".li-tot").addEventListener("input", (e) => (STATE.lineItems[idx].line_total = parseFloat(e.target.value) || 0));
      row.querySelector(".li-del").addEventListener("click", () => {
        STATE.lineItems.splice(idx, 1);
        renderLineItems();
      });
    });
  }

  document.getElementById("addLineItemBtn").addEventListener("click", () => {
    STATE.lineItems.push({ description: "", quantity: 1, unit_price: 0, line_total: 0 });
    renderLineItems();
  });

  document.getElementById("toggleRawOcrBtn").addEventListener("click", () => {
    document.getElementById("rawOcrBox").classList.toggle("hidden");
  });

  document.getElementById("cameraInput").addEventListener("change", (e) => {
    if (e.target.files[0]) runReceiptAnalysis({ file: e.target.files[0] });
  });
  document.getElementById("fileInput").addEventListener("change", (e) => {
    if (e.target.files[0]) runReceiptAnalysis({ file: e.target.files[0] });
  });
  document.getElementById("analyzeSampleBtn").addEventListener("click", () => {
    const sampleName = document.getElementById("sampleSelect").value;
    if (sampleName) runReceiptAnalysis({ sampleName });
  });

  // Vendor Trie Autocomplete
  let acTimer = null;
  const fVendorInput = document.getElementById("fVendor");
  const acBox = document.getElementById("vendorSuggestions");
  fVendorInput.addEventListener("input", () => {
    clearTimeout(acTimer);
    const prefix = fVendorInput.value.trim();
    if (!prefix) {
      acBox.classList.add("hidden");
      return;
    }
    acTimer = setTimeout(async () => {
      try {
        const resp = await apiFetch(`/api/vendors/autocomplete?prefix=${encodeURIComponent(prefix)}`);
        const data = await resp.json();
        const sugs = data.suggestions || [];
        if (!sugs.length) {
          acBox.classList.add("hidden");
          return;
        }
        acBox.innerHTML = sugs.map((s) => `<div class="autocomplete-item">${escapeHtml(s)}</div>`).join("");
        acBox.classList.remove("hidden");
        acBox.querySelectorAll(".autocomplete-item").forEach((el) => {
          el.addEventListener("click", () => {
            fVendorInput.value = el.textContent;
            acBox.classList.add("hidden");
          });
        });
      } catch (_) {}
    }, 180);
  });

  document.getElementById("saveInvoiceForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const statusEl = document.getElementById("saveStatus");
    statusEl.textContent = "Saving...";
    try {
      const subVal = document.getElementById("fSubtotal").value;
      const payload = {
        vendor_name: document.getElementById("fVendor").value.trim(),
        category_name: document.getElementById("fCategory").value,
        invoice_date: document.getElementById("fDate").value,
        invoice_number: document.getElementById("fInvNum").value.trim() || null,
        subtotal: subVal === "" ? null : parseFloat(subVal),
        tax: parseFloat(document.getElementById("fTax").value || "0"),
        total: parseFloat(document.getElementById("fTotal").value || "0"),
        currency: document.getElementById("fCurrency").value,
        notes: document.getElementById("fNotes").value.trim() || null,
        raw_text: STATE.lastAnalysis ? STATE.lastAnalysis.ocr_text : null,
        ocr_confidence: STATE.lastAnalysis ? STATE.lastAnalysis.ocr_confidence : null,
        items: STATE.lineItems.filter((it) => it.description.trim().length > 0),
      };
      const resp = await apiFetch("/api/receipts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const saved = await resp.json();
      statusEl.textContent = saved.is_duplicate
        ? `Saved #${saved.invoice_id} (potential duplicate flagged).`
        : `Saved Invoice #${saved.invoice_id}!`;
      refreshDashboard();
    } catch (err) {
      statusEl.textContent = `Error: ${err.message}`;
    }
  });

  // TAB 2 & 3: Dashboard, Charts, Ledger & Audit
  function buildFilterParams() {
    const params = new URLSearchParams();
    params.set("currency", STATE.currency);
    params.set("usd_to_inr", String(STATE.usdToInr));
    const s = document.getElementById("filterStartDate").value;
    const e = document.getElementById("filterEndDate").value;
    const c = document.getElementById("filterCategory").value;
    const v = document.getElementById("filterVendor").value;
    const anom = document.getElementById("filterAnomaliesOnly").checked;
    if (s) params.set("start_date", s);
    if (e) params.set("end_date", e);
    if (c && c !== "all") params.set("category", c);
    if (v && v !== "all") params.set("vendor", v);
    if (anom) params.set("anomalies_only", "true");
    params.set("zscore_threshold", document.getElementById("zThreshold").value);
    params.set("iqr_multiplier", document.getElementById("iqrMultiplier").value);
    params.set("hypothesis_test", document.getElementById("hypothesisSelect").value);
    return params;
  }

  async function refreshDashboard() {
    try {
      const params = buildFilterParams();
      const resp = await apiFetch(`/api/dashboard?${params.toString()}`);
      const data = await resp.json();
      STATE.dashboardData = data;
      renderDashboard(data);
    } catch (err) {
      console.error("Dashboard load error:", err);
    }
  }

  function renderDashboard(data) {
    const sym = data.symbol || "₹";
    document.getElementById("kpiTotalSpend").textContent = fmtMoney(data.kpis.total_spend);
    document.getElementById("kpiInvoiceCount").textContent = String(data.kpis.invoice_count);
    document.getElementById("kpiAvgInvoice").textContent = fmtMoney(data.kpis.avg_invoice);
    document.getElementById("kpiAnomalies").textContent = String(data.kpis.flagged_anomalies);

    document.getElementById("chartCatTitle").textContent = `Spend by Category (${sym})`;
    document.getElementById("chartTrendTitle").textContent = `Spend Over Time (${sym})`;
    document.getElementById("chartVendorTitle").textContent = `Top Vendors (${sym})`;

    // Sync filter dropdowns cleanly while preserving current selection
    const catSel = document.getElementById("filterCategory");
    const prevCat = catSel.value;
    catSel.innerHTML = `<option value="all">All Categories</option>` +
      (data.filters.categories || []).map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
    if ([...catSel.options].some((o) => o.value === prevCat)) catSel.value = prevCat;

    const vendSel = document.getElementById("filterVendor");
    const prevVend = vendSel.value;
    vendSel.innerHTML = `<option value="all">All Vendors</option>` +
      (data.filters.vendors || []).map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("");
    if ([...vendSel.options].some((o) => o.value === prevVend)) vendSel.value = prevVend;

    const palette = ["#116949", "#C89B3C", "#2EAD7B", "#2B3642", "#6E8F7E"];
    renderHorizontalBarChart("chartByCategory", data.charts.by_category, "category", "spend", palette, sym);
    renderDonutChart("chartCategoryDonut", data.charts.by_category, palette, sym);
    renderAreaChart("chartByDate", data.charts.by_date, sym);
    renderHorizontalBarChart("chartTopVendors", data.charts.top_vendors, "vendor", "spend", ["#116949"], sym);

    renderLedgerTable(data.invoices, sym);
    renderAuditSection(data.anomalies, data.duplicates, sym);
  }

  function showTooltip(evt, html) {
    const tt = document.getElementById("chartTooltip");
    tt.innerHTML = html;
    tt.style.left = `${evt.clientX + 12}px`;
    tt.style.top = `${evt.clientY - 28}px`;
    tt.classList.remove("hidden");
  }
  function hideTooltip() {
    document.getElementById("chartTooltip").classList.add("hidden");
  }

  function renderHorizontalBarChart(containerId, rows, labelKey, valKey, colors, sym) {
    const el = document.getElementById(containerId);
    if (!rows || !rows.length) {
      el.innerHTML = `<p class="muted">No data to display</p>`;
      return;
    }
    const W = 440;
    const rowH = 34;
    const H = Math.max(180, rows.length * rowH + 24);
    const padL = 132;
    const padR = 70;
    const maxVal = Math.max(...rows.map((r) => r[valKey]), 1);
    const barW = W - padL - padR;

    const bars = rows
      .map((r, i) => {
        const y = 12 + i * rowH;
        const w = Math.max(4, (r[valKey] / maxVal) * barW);
        const col = colors[i % colors.length];
        const label = String(r[labelKey]).slice(0, 18);
        return `
          <g class="svg-bar-grp" data-tip="${escapeHtml(r[labelKey])}: ${sym}${Number(r[valKey]).toLocaleString()} (${r.invoices} inv)">
            <text x="${padL - 8}" y="${y + 17}" text-anchor="end" font-size="11.5" fill="#2B3642" font-weight="600">${escapeHtml(label)}</text>
            <rect x="${padL}" y="${y + 4}" width="${w}" height="20" rx="5" fill="${col}"></rect>
            <text x="${padL + w + 6}" y="${y + 18}" font-size="11" fill="#5C6F66" font-weight="600">${sym}${Math.round(r[valKey]).toLocaleString()}</text>
          </g>`;
      })
      .join("");

    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${bars}</svg>`;
    el.querySelectorAll(".svg-bar-grp").forEach((g) => {
      g.addEventListener("mousemove", (e) => showTooltip(e, g.dataset.tip));
      g.addEventListener("mouseleave", hideTooltip);
    });
  }

  function renderDonutChart(containerId, rows, colors, sym) {
    const el = document.getElementById(containerId);
    if (!rows || !rows.length) {
      el.innerHTML = `<p class="muted">No data to display</p>`;
      return;
    }
    const total = rows.reduce((s, r) => s + r.spend, 0) || 1;
    const cx = 115, cy = 115, r = 78, inner = 44;
    let angle = -Math.PI / 2;

    const slices = rows
      .map((row, i) => {
        const frac = row.spend / total;
        const sweep = Math.max(0.02, frac * Math.PI * 2);
        const x1 = cx + r * Math.cos(angle);
        const y1 = cy + r * Math.sin(angle);
        const x2 = cx + r * Math.cos(angle + sweep);
        const y2 = cy + r * Math.sin(angle + sweep);
        const ix1 = cx + inner * Math.cos(angle + sweep);
        const iy1 = cy + inner * Math.sin(angle + sweep);
        const ix2 = cx + inner * Math.cos(angle);
        const iy2 = cy + inner * Math.sin(angle);
        const large = sweep > Math.PI ? 1 : 0;
        const d = `M ${x1} ${y1} A ${r} ${r} 0 ${large} 1 ${x2} ${y2} L ${ix1} ${iy1} A ${inner} ${inner} 0 ${large} 0 ${ix2} ${iy2} Z`;
        angle += sweep;
        const pct = (frac * 100).toFixed(1);
        return `<path d="${d}" fill="${colors[i % colors.length]}" stroke="#FFF" stroke-width="2" class="svg-slice" data-tip="${escapeHtml(row.category)}: ${sym}${Number(row.spend).toLocaleString()} (${pct}%)" />`;
      })
      .join("");

    const legend = rows
      .map((row, i) => {
        const y = 38 + i * 28;
        return `<rect x="235" y="${y}" width="12" height="12" rx="3" fill="${colors[i % colors.length]}" />
                <text x="254" y="${y + 10}" font-size="12" fill="#2B3642" font-weight="600">${escapeHtml(row.category)} (${((row.spend / total) * 100).toFixed(0)}%)</text>`;
      })
      .join("");

    el.innerHTML = `<svg viewBox="0 0 400 230" width="100%" height="230">${slices}${legend}</svg>`;
    el.querySelectorAll(".svg-slice").forEach((s) => {
      s.addEventListener("mousemove", (e) => showTooltip(e, s.dataset.tip));
      s.addEventListener("mouseleave", hideTooltip);
    });
  }

  function renderAreaChart(containerId, rows, sym) {
    const el = document.getElementById(containerId);
    if (!rows || !rows.length) {
      el.innerHTML = `<p class="muted">No data to display</p>`;
      return;
    }
    const W = 440, H = 230, padL = 55, padR = 20, padT = 18, padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxVal = Math.max(...rows.map((r) => r.spend), 1);

    const pts = rows.map((r, i) => {
      const x = rows.length === 1 ? padL + plotW / 2 : padL + (i / (rows.length - 1)) * plotW;
      const y = padT + plotH - (r.spend / maxVal) * plotH;
      return { x, y, ...r };
    });

    const lineD = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x} ${p.y}`).join(" ");
    const areaD = `${lineD} L ${pts[pts.length - 1].x} ${padT + plotH} L ${pts[0].x} ${padT + plotH} Z`;
    const circles = pts
      .map(
        (p) => `<circle cx="${p.x}" cy="${p.y}" r="4.5" fill="#C89B3C" stroke="#116949" stroke-width="2" class="svg-pt" data-tip="${escapeHtml(p.date)}: ${sym}${Number(p.spend).toLocaleString()} (${p.invoices} inv)" />`
      )
      .join("");

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="230">
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#D4E2DB" />
        <path d="${areaD}" fill="#2EAD7B" fill-opacity="0.22" />
        <path d="${lineD}" fill="none" stroke="#116949" stroke-width="2.5" />
        ${circles}
        <text x="${padL}" y="${H - 10}" font-size="10.5" fill="#5C6F66">${escapeHtml(pts[0].date)}</text>
        <text x="${W - padR}" y="${H - 10}" text-anchor="end" font-size="10.5" fill="#5C6F66">${escapeHtml(pts[pts.length - 1].date)}</text>
        <text x="${padL - 6}" y="${padT + 8}" text-anchor="end" font-size="10.5" fill="#5C6F66">${sym}${Math.round(maxVal).toLocaleString()}</text>
      </svg>`;
    el.querySelectorAll(".svg-pt").forEach((c) => {
      c.addEventListener("mousemove", (e) => showTooltip(e, c.dataset.tip));
      c.addEventListener("mouseleave", hideTooltip);
    });
  }

  function renderLedgerTable(invoices, sym) {
    const wrap = document.getElementById("ledgerTableWrap");
    if (!invoices || !invoices.length) {
      wrap.innerHTML = `<p class="muted">No invoices in this workspace yet. Scan a receipt or load demo data.</p>`;
      return;
    }
    const rowsHtml = invoices
      .map(
        (inv) => `
      <tr>
        <td>#${inv.invoice_id}</td>
        <td>${escapeHtml(inv.invoice_date)}</td>
        <td><strong>${escapeHtml(inv.vendor_name)}</strong></td>
        <td>${escapeHtml(inv.category_name)}</td>
        <td><strong>${sym}${Number(inv.display_total).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</strong></td>
        <td>${inv.is_anomaly ? `<span class="badge-flag">Anomaly</span>` : `<span class="badge-ok">Normal</span>`}</td>
        <td><button class="btn-danger-outline btn-sm del-inv-btn" data-id="${inv.invoice_id}">Delete</button></td>
      </tr>`
      )
      .join("");

    wrap.innerHTML = `
      <table class="ledger-table">
        <thead>
          <tr><th>ID</th><th>Date</th><th>Vendor</th><th>Category</th><th>Total (${sym})</th><th>Status</th><th></th></tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>`;

    wrap.querySelectorAll(".del-inv-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.id;
        await apiFetch(`/api/invoices/${id}`, { method: "DELETE" });
        refreshDashboard();
      });
    });
  }

  function renderAuditSection(anomalies, duplicates, sym) {
    const hb = document.getElementById("hypothesisBanner");
    if (anomalies.hypothesis_test) {
      const ht = anomalies.hypothesis_test;
      hb.textContent = `Hypothesis Test: ${ht.test_name} | stat=${ht.statistic.toFixed(4)} | p=${ht.p_value.toFixed(4)} | significant=${ht.is_significant}`;
    } else {
      hb.textContent = "Hypothesis test requires at least 2 categories with sufficient invoices.";
    }

    const aList = document.getElementById("anomaliesList");
    if (!anomalies.items || !anomalies.items.length) {
      aList.innerHTML = `<p class="muted">No statistical anomalies detected under current thresholds.</p>`;
    } else {
      aList.innerHTML = anomalies.items
        .map(
          (a) => `
        <div class="audit-item">
          <div>
            <strong>#${a.invoice_id} ${escapeHtml(a.vendor_name)}</strong>
            <span class="badge-flag" style="margin-left:0.4rem;">${escapeHtml(a.category_name)}</span>
            <div class="muted">${escapeHtml(a.invoice_date)} &bull; ${escapeHtml(a.reasons)}</div>
          </div>
          <div style="font-weight:800;">${sym}${Number(a.display_total).toLocaleString("en-IN", { minimumFractionDigits: 2 })}</div>
        </div>`
        )
        .join("");
    }

    const dList = document.getElementById("duplicatesList");
    if (!duplicates || !duplicates.length) {
      dList.innerHTML = `<p class="muted">No duplicate invoices detected.</p>`;
    } else {
      dList.innerHTML = duplicates
        .map(
          (d) => `
        <div class="audit-item">
          <div><strong>${escapeHtml(d.vendor)}</strong> &bull; ${escapeHtml(d.date)}</div>
          <div><span class="badge-flag">${d.occurrences} copies</span> &bull; <strong>${sym}${Number(d.display_total).toLocaleString("en-IN", { minimumFractionDigits: 2 })}</strong></div>
        </div>`
        )
        .join("");
    }
  }

  // Filter & Workspace Listeners
  ["filterStartDate", "filterEndDate", "filterCategory", "filterVendor", "filterAnomaliesOnly"].forEach((id) => {
    document.getElementById(id).addEventListener("change", refreshDashboard);
  });

  document.getElementById("zThreshold").addEventListener("input", (e) => {
    document.getElementById("zValLabel").textContent = e.target.value;
  });
  document.getElementById("iqrMultiplier").addEventListener("input", (e) => {
    document.getElementById("iqrValLabel").textContent = e.target.value;
  });
  ["zThreshold", "iqrMultiplier", "hypothesisSelect"].forEach((id) => {
    document.getElementById(id).addEventListener("change", refreshDashboard);
  });

  document.getElementById("persistAnomaliesBtn").addEventListener("click", async () => {
    const resp = await apiFetch("/api/anomalies/persist", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        zscore_threshold: parseFloat(document.getElementById("zThreshold").value),
        iqr_multiplier: parseFloat(document.getElementById("iqrMultiplier").value),
        hypothesis_test: document.getElementById("hypothesisSelect").value,
      }),
    });
    const res = await resp.json();
    const msg = document.getElementById("persistMsg");
    msg.textContent = `Updated SQLite: ${res.flagged} flagged, ${res.cleared} cleared.`;
    msg.classList.remove("hidden");
    refreshDashboard();
  });

  document.getElementById("downloadCsvBtn").addEventListener("click", async () => {
    const params = buildFilterParams();
    const resp = await apiFetch(`/api/export/csv?${params.toString()}`);
    const blob = await resp.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "expenses_export.csv";
    a.click();
  });

  document.getElementById("seedDemoBtn").addEventListener("click", async () => {
    await apiFetch("/api/workspaces/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed: true }),
    });
    refreshDashboard();
  });

  document.getElementById("clearDbBtn").addEventListener("click", async () => {
    await apiFetch("/api/workspaces/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed: false }),
    });
    refreshDashboard();
  });

  // TAB 4: Chatbot
  async function sendChatQuery(queryText) {
    const stream = document.getElementById("chatMessages");
    stream.insertAdjacentHTML(
      "beforeend",
      `<div class="chat-bubble">
         <img src="/assets/user_avatar.png" alt="User" class="chat-avatar" />
         <div class="chat-body">${escapeHtml(queryText)}</div>
       </div>`
    );

    try {
      const resp = await apiFetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: queryText,
          currency: STATE.currency,
          usd_to_inr: STATE.usdToInr,
        }),
      });
      const data = await resp.json();
      stream.insertAdjacentHTML(
        "beforeend",
        `<div class="chat-bubble">
           <img src="/assets/logo.png" alt="Bot" class="chat-avatar" />
           <div class="chat-body"><span class="chat-intent">[${escapeHtml(data.intent)}]</span>${escapeHtml(data.answer)}</div>
         </div>`
      );
      stream.lastElementChild.scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      stream.insertAdjacentHTML(
        "beforeend",
        `<div class="banner banner-danger">${escapeHtml(err.message)}</div>`
      );
    }
  }

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => sendChatQuery(btn.dataset.query));
  });

  document.getElementById("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = document.getElementById("chatInput");
    const q = inp.value.trim();
    if (!q) return;
    inp.value = "";
    sendChatQuery(q);
  });

  // Boot
  setupTopbarControls();
  loadSampleList();
  refreshDashboard();
})();
