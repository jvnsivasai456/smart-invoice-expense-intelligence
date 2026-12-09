/* Invoice & Expense Intelligence — User-Friendly PWA Client */
(() => {
  const STATE = {
    token: localStorage.getItem("expenseiq_token") || "",
    username: localStorage.getItem("expenseiq_user") || "",
    currency: localStorage.getItem("expenseiq_currency") || "INR",
    usdToInr: parseFloat(localStorage.getItem("expenseiq_rate") || "84.0") || 84.0,
    monthlyBudgetUsd: parseFloat(localStorage.getItem("expenseiq_budget_usd") || "2500.0") || 2500.0,
    lastAnalysis: null,
    lineItems: [],
    deferredInstallPrompt: null,
    dashboardData: null,
    searchQuery: "",
  };

  function showToast(message, type = "ok") {
    const box = document.getElementById("toastContainer");
    const t = document.createElement("div");
    t.className = `toast ${type}`;
    t.textContent = message;
    box.appendChild(t);
    setTimeout(() => t.remove(), 3200);
  }

  async function apiFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});
    if (STATE.token) {
      headers.set("Authorization", `Bearer ${STATE.token}`);
    }
    const resp = await fetch(url, { ...options, headers });
    if (resp.status === 401 && !url.startsWith("/api/auth/")) {
      setSignedOutState();
      throw new Error("Please sign in to continue.");
    }
    if (!resp.ok) {
      let msg = `Something went wrong (${resp.status})`;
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

  // Register Service Worker & PWA install prompt
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    STATE.deferredInstallPrompt = e;
    const btn = document.getElementById("installAppBtn");
    if (btn) btn.textContent = "+ Install App";
  });

  // Modals
  function openModal(title, html) {
    document.getElementById("modalTitle").textContent = title;
    document.getElementById("modalBody").innerHTML = html;
    document.getElementById("modalBackdrop").classList.remove("hidden");
  }
  function closeModal() {
    document.getElementById("modalBackdrop").classList.add("hidden");
  }
  document.getElementById("closeModalBtn").addEventListener("click", closeModal);
  document.getElementById("modalBackdrop").addEventListener("click", (e) => {
    if (e.target.id === "modalBackdrop") closeModal();
  });

  function setSignedOutState() {
    STATE.token = "";
    STATE.username = "";
    STATE.lastAnalysis = null;
    STATE.dashboardData = null;
    localStorage.removeItem("expenseiq_token");
    localStorage.removeItem("expenseiq_user");
    document.getElementById("authSection").classList.remove("hidden");
    document.getElementById("appWorkspace").classList.add("hidden");
    document.getElementById("userBadgePill").classList.add("hidden");
    document.getElementById("logoutBtn").classList.add("hidden");
    document.getElementById("analysisContainer").classList.add("hidden");
  }

  function setSignedInState(username, token) {
    STATE.username = username;
    STATE.token = token;
    localStorage.setItem("expenseiq_token", token);
    localStorage.setItem("expenseiq_user", username);
    document.getElementById("authSection").classList.add("hidden");
    document.getElementById("appWorkspace").classList.remove("hidden");
    const pill = document.getElementById("userBadgePill");
    pill.textContent = `@${username}`;
    pill.classList.remove("hidden");
    document.getElementById("logoutBtn").classList.remove("hidden");
    document.getElementById("authError").classList.add("hidden");
    resetChatGreeting();
    loadSampleList();
    refreshDashboard();
  }

  function setupAuthAndTopbar() {
    const showLogin = document.getElementById("showLoginTab");
    const showReg = document.getElementById("showRegisterTab");
    const loginForm = document.getElementById("loginForm");
    const regForm = document.getElementById("registerForm");
    const errBox = document.getElementById("authError");

    showLogin.addEventListener("click", () => {
      showLogin.classList.add("active");
      showReg.classList.remove("active");
      loginForm.classList.remove("hidden");
      regForm.classList.add("hidden");
      errBox.classList.add("hidden");
    });

    showReg.addEventListener("click", () => {
      showReg.classList.add("active");
      showLogin.classList.remove("active");
      regForm.classList.remove("hidden");
      loginForm.classList.add("hidden");
      errBox.classList.add("hidden");
    });

    loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      errBox.classList.add("hidden");
      try {
        const resp = await apiFetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            username: document.getElementById("loginUsername").value.trim(),
            password: document.getElementById("loginPassword").value,
          }),
        });
        const data = await resp.json();
        loginForm.reset();
        setSignedInState(data.username, data.token);
        showToast(`Signed in as @${data.username}`);
      } catch (err) {
        errBox.textContent = err.message;
        errBox.classList.remove("hidden");
      }
    });

    regForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      errBox.classList.add("hidden");
      const pw1 = document.getElementById("regPassword").value;
      const pw2 = document.getElementById("regPassword2").value;
      if (pw1 !== pw2) {
        errBox.textContent = "Passwords do not match.";
        errBox.classList.remove("hidden");
        return;
      }
      try {
        const resp = await apiFetch("/api/auth/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            username: document.getElementById("regUsername").value.trim(),
            password: pw1,
            seed_demo: document.getElementById("regSeedDemo").checked,
          }),
        });
        const data = await resp.json();
        regForm.reset();
        setSignedInState(data.username, data.token);
        showToast(`Welcome @${data.username}!`);
      } catch (err) {
        errBox.textContent = err.message;
        errBox.classList.remove("hidden");
      }
    });

    document.getElementById("logoutBtn").addEventListener("click", async () => {
      try {
        await apiFetch("/api/auth/logout", { method: "POST" });
      } catch (_) {}
      setSignedOutState();
      showToast("Signed out");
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
      if (STATE.token) refreshDashboard();
      showToast(`Display currency set to ${STATE.currency}`);
    });

    document.getElementById("installAppBtn").addEventListener("click", async () => {
      if (STATE.deferredInstallPrompt) {
        STATE.deferredInstallPrompt.prompt();
        await STATE.deferredInstallPrompt.userChoice;
        STATE.deferredInstallPrompt = null;
        return;
      }
      openModal(
        "Install on Your Phone or PC",
        `<p><strong>Android (Chrome):</strong> Tap <b>⋮</b> &rarr; <b>Install app</b> or <b>Add to Home screen</b>.</p>
         <p><strong>iPhone / iPad (Safari):</strong> Tap the <b>Share ↑</b> icon &rarr; <b>Add to Home Screen</b>.</p>
         <p><strong>Desktop (Chrome / Edge):</strong> Click the <b>Install</b> icon inside the browser address bar.</p>`
      );
    });
  }

  // Tab Switching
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

  // Quick Add / Edit Expense Modal
  function openExpenseModal(existing = null) {
    const isEdit = Boolean(existing);
    const today = new Date().toISOString().slice(0, 10);
    const defaultTotal = isEdit ? Number(existing.raw_total).toFixed(2) : "";
    openModal(
      isEdit ? `Edit Expense #${existing.invoice_id}` : "Add Expense Manually",
      `<form id="modalExpenseForm" class="modal-form-grid">
         <div class="form-field form-span-full">
           <label>Store / Merchant *</label>
           <input id="mVendor" type="text" class="input-control" required value="${isEdit ? escapeHtml(existing.vendor_name) : ""}" placeholder="e.g. Swiggy, Uber, Amazon" />
         </div>
         <div class="form-field">
           <label>Category</label>
           <select id="mCategory" class="input-control">
             ${["food", "travel", "office", "utilities", "other"]
               .map((c) => `<option value="${c}" ${isEdit && existing.category_name === c ? "selected" : ""}>${c}</option>`)
               .join("")}
           </select>
         </div>
         <div class="form-field">
           <label>Date *</label>
           <input id="mDate" type="date" class="input-control" required value="${isEdit ? escapeHtml(existing.invoice_date) : today}" />
         </div>
         <div class="form-field">
           <label>Amount (${isEdit ? escapeHtml(existing.currency) : "USD base / INR"}) *</label>
           <input id="mTotal" type="number" step="0.01" min="0" class="input-control" required value="${defaultTotal}" placeholder="0.00" />
         </div>
         <div class="form-field">
           <label>Notes</label>
           <input id="mNotes" type="text" class="input-control" value="${isEdit ? escapeHtml(existing.notes || "") : ""}" placeholder="Optional note" />
         </div>
         ${
           !isEdit && STATE.currency === "INR"
             ? `<div class="form-span-full muted" style="font-size:0.78rem;">Enter amount in USD base or switch currency; INR mode converts saved values at 1 USD = ₹${STATE.usdToInr}.</div>`
             : ""
         }
         <div class="form-span-full form-actions" style="margin-top:0.4rem;">
           <button type="submit" class="btn-primary">${isEdit ? "Update Expense" : "Save Expense"}</button>
           <button type="button" id="mCancelBtn" class="btn-outline">Cancel</button>
         </div>
       </form>`
    );

    document.getElementById("mCancelBtn").addEventListener("click", closeModal);
    document.getElementById("modalExpenseForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        if (isEdit) {
          await apiFetch(`/api/invoices/${existing.invoice_id}`, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              vendor_name: document.getElementById("mVendor").value.trim(),
              category_name: document.getElementById("mCategory").value,
              invoice_date: document.getElementById("mDate").value,
              total: parseFloat(document.getElementById("mTotal").value || "0"),
              notes: document.getElementById("mNotes").value.trim(),
            }),
          });
          showToast("Expense updated");
        } else {
          await apiFetch("/api/receipts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              vendor_name: document.getElementById("mVendor").value.trim(),
              category_name: document.getElementById("mCategory").value,
              invoice_date: document.getElementById("mDate").value,
              total: parseFloat(document.getElementById("mTotal").value || "0"),
              currency: "USD",
              notes: document.getElementById("mNotes").value.trim() || null,
            }),
          });
          showToast("Expense saved to ledger");
        }
        closeModal();
        refreshDashboard();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  }

  document.getElementById("quickManualBtn").addEventListener("click", () => openExpenseModal(null));
  document.getElementById("overviewAddBtn").addEventListener("click", () => openExpenseModal(null));
  document.getElementById("onboardAddBtn").addEventListener("click", () => openExpenseModal(null));
  document.getElementById("onboardDemoBtn").addEventListener("click", async () => {
    await apiFetch("/api/workspaces/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed: true }),
    });
    refreshDashboard();
    showToast("Loaded 22 sample receipts");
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
      showToast("Receipt read successfully!");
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
      `Enhanced Scan (Straightened ${data.skew_angle}°)`;

    document.getElementById("scanOcrConf").textContent = `${data.ocr_confidence.toFixed(1)}%`;
    document.getElementById("scanPredCat").textContent = data.predicted_category.toUpperCase();
    document.getElementById("scanMlConf").textContent =
      data.ml_confidence !== null ? `${data.ml_confidence.toFixed(1)}%` : "Auto Rule";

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
      container.innerHTML = `<p class="muted">No items listed. Click "+ Add Item" if needed.</p>`;
      return;
    }
    container.innerHTML = STATE.lineItems
      .map(
        (it, idx) => `
      <div class="line-item-row" data-idx="${idx}">
        <input type="text" class="input-control li-desc" placeholder="Item name" value="${escapeHtml(it.description)}" />
        <input type="number" step="0.01" min="0.01" class="input-control li-qty" placeholder="Qty" value="${it.quantity}" />
        <input type="number" step="0.01" min="0" class="input-control li-unit" placeholder="Price" value="${it.unit_price}" />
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
        ? `Saved #${saved.invoice_id} (duplicate alert flagged)`
        : `Saved #${saved.invoice_id}!`;
      showToast(saved.is_duplicate ? "Saved (duplicate flagged)" : "Receipt saved to ledger");
      refreshDashboard();
    } catch (err) {
      statusEl.textContent = "";
      showToast(err.message, "error");
    }
  });

  // Budget Target Handler
  function updateBudgetBar(totalDisplaySpend) {
    const budgetInDisplay = STATE.currency === "INR" ? STATE.monthlyBudgetUsd * STATE.usdToInr : STATE.monthlyBudgetUsd;
    const pct = budgetInDisplay > 0 ? Math.min(100, (totalDisplaySpend / budgetInDisplay) * 100) : 0;
    const fill = document.getElementById("budgetFillBar");
    fill.style.width = `${pct.toFixed(1)}%`;
    fill.classList.remove("warn", "over");
    if (pct >= 100) fill.classList.add("over");
    else if (pct >= 75) fill.classList.add("warn");

    document.getElementById("budgetSummaryText").textContent =
      `${fmtMoney(totalDisplaySpend)} spent of ${fmtMoney(budgetInDisplay)} target (${pct.toFixed(0)}%)`;
  }

  document.getElementById("editBudgetBtn").addEventListener("click", () => {
    const currentDisplay = STATE.currency === "INR" ? Math.round(STATE.monthlyBudgetUsd * STATE.usdToInr) : STATE.monthlyBudgetUsd;
    openModal(
      `Set Spending Target (${STATE.currency})`,
      `<form id="budgetForm" class="form-field">
         <label>Monthly / Period Spending Limit (${STATE.currency})</label>
         <input id="bTargetInput" type="number" step="1" min="1" class="input-control" value="${currentDisplay}" required />
         <div class="form-actions" style="margin-top:0.85rem;">
           <button type="submit" class="btn-primary">Save Target</button>
         </div>
       </form>`
    );
    document.getElementById("budgetForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const val = parseFloat(document.getElementById("bTargetInput").value || "2500");
      STATE.monthlyBudgetUsd = STATE.currency === "INR" ? val / STATE.usdToInr : val;
      localStorage.setItem("expenseiq_budget_usd", String(STATE.monthlyBudgetUsd));
      closeModal();
      if (STATE.dashboardData) updateBudgetBar(STATE.dashboardData.kpis.total_spend);
      showToast("Spending target updated");
    });
  });

  // Dashboard, Charts, Ledger & Audit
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
    const isEmptyPrivate = data.kpis.invoice_count === 0 && !STATE.searchQuery;
    document.getElementById("emptyOnboardingBanner").classList.toggle("hidden", !isEmptyPrivate);

    document.getElementById("kpiTotalSpend").textContent = fmtMoney(data.kpis.total_spend);
    document.getElementById("kpiInvoiceCount").textContent = String(data.kpis.invoice_count);
    document.getElementById("kpiAvgInvoice").textContent = fmtMoney(data.kpis.avg_invoice);
    document.getElementById("kpiAnomalies").textContent = String(data.kpis.flagged_anomalies);
    updateBudgetBar(data.kpis.total_spend);

    document.getElementById("chartCatTitle").textContent = `Spending by Category (${sym})`;
    document.getElementById("chartTrendTitle").textContent = `Spending Timeline (${sym})`;
    document.getElementById("chartVendorTitle").textContent = `Top Stores & Vendors (${sym})`;

    const catSel = document.getElementById("filterCategory");
    const prevCat = catSel.value;
    catSel.innerHTML = `<option value="all">All Categories</option>` +
      (data.filters.categories || []).map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
    if ([...catSel.options].some((o) => o.value === prevCat)) catSel.value = prevCat;

    const vendSel = document.getElementById("filterVendor");
    const prevVend = vendSel.value;
    vendSel.innerHTML = `<option value="all">All Stores</option>` +
      (data.filters.vendors || []).map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("");
    if ([...vendSel.options].some((o) => o.value === prevVend)) vendSel.value = prevVend;

    const palette = ["#116949", "#C89B3C", "#2EAD7B", "#2B3642", "#6E8F7E"];
    renderHorizontalBarChart("chartByCategory", data.charts.by_category, "category", "spend", palette, sym);
    renderDonutChart("chartCategoryDonut", data.charts.by_category, palette, sym);
    renderAreaChart("chartByDate", data.charts.by_date, sym);
    renderHorizontalBarChart("chartTopVendors", data.charts.top_vendors, "vendor", "spend", ["#116949"], sym);

    const q = STATE.searchQuery.trim().toLowerCase();
    const visibleInvoices = q
      ? data.invoices.filter(
          (inv) =>
            inv.vendor_name.toLowerCase().includes(q) ||
            inv.category_name.toLowerCase().includes(q) ||
            (inv.notes || "").toLowerCase().includes(q) ||
            inv.invoice_date.includes(q)
        )
      : data.invoices;

    renderLedgerViews(visibleInvoices, sym);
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
      el.innerHTML = `<p class="muted">No data yet</p>`;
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
          <g class="svg-bar-grp" data-tip="${escapeHtml(r[labelKey])}: ${sym}${Number(r[valKey]).toLocaleString()} (${r.invoices} receipts)">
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
      el.innerHTML = `<p class="muted">No data yet</p>`;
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
      el.innerHTML = `<p class="muted">No data yet</p>`;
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
        (p) => `<circle cx="${p.x}" cy="${p.y}" r="4.5" fill="#C89B3C" stroke="#116949" stroke-width="2" class="svg-pt" data-tip="${escapeHtml(p.date)}: ${sym}${Number(p.spend).toLocaleString()} (${p.invoices} receipts)" />`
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

  function renderLedgerViews(invoices, sym) {
    const wrap = document.getElementById("ledgerTableWrap");
    const mobileList = document.getElementById("ledgerMobileList");
    document.getElementById("ledgerCountLabel").textContent = `${invoices.length} expense(s) shown`;

    if (!invoices || !invoices.length) {
      const emptyMsg = `<p class="muted">No matching expenses found.</p>`;
      wrap.innerHTML = emptyMsg;
      mobileList.innerHTML = emptyMsg;
      return;
    }

    const rowsHtml = invoices
      .map(
        (inv) => `
      <tr>
        <td>${escapeHtml(inv.invoice_date)}</td>
        <td>
          <strong>${escapeHtml(inv.vendor_name)}</strong>
          ${inv.notes ? `<div class="muted" style="font-size:0.74rem;">${escapeHtml(inv.notes)}</div>` : ""}
        </td>
        <td><span class="badge-cat">${escapeHtml(inv.category_name)}</span></td>
        <td><strong>${sym}${Number(inv.display_total).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</strong></td>
        <td>${inv.is_anomaly ? `<span class="badge-flag">Review</span>` : `<span class="badge-ok">Normal</span>`}</td>
        <td style="white-space:nowrap;">
          <button class="btn-outline btn-sm edit-inv-btn" data-id="${inv.invoice_id}">Edit</button>
          <button class="btn-danger-outline btn-sm del-inv-btn" data-id="${inv.invoice_id}">Delete</button>
        </td>
      </tr>`
      )
      .join("");

    wrap.innerHTML = `
      <table class="ledger-table">
        <thead>
          <tr><th>Date</th><th>Store</th><th>Category</th><th>Amount (${sym})</th><th>Status</th><th></th></tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>`;

    mobileList.innerHTML = invoices
      .map(
        (inv) => `
      <div class="mobile-expense-card">
        <div>
          <strong>${escapeHtml(inv.vendor_name)}</strong>
          <div class="muted">${escapeHtml(inv.invoice_date)} &bull; ${escapeHtml(inv.category_name)} ${inv.is_anomaly ? "• ⚠ Review" : ""}</div>
        </div>
        <div style="text-align:right;">
          <div style="font-weight:800;">${sym}${Number(inv.display_total).toLocaleString("en-IN", { minimumFractionDigits: 2 })}</div>
          <div style="margin-top:0.3rem;">
            <button class="btn-outline btn-sm edit-inv-btn" data-id="${inv.invoice_id}">Edit</button>
            <button class="btn-danger-outline btn-sm del-inv-btn" data-id="${inv.invoice_id}">✕</button>
          </div>
        </div>
      </div>`
      )
      .join("");

    const bindRowActions = (root) => {
      root.querySelectorAll(".edit-inv-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const id = Number(btn.dataset.id);
          const item = invoices.find((x) => x.invoice_id === id);
          if (item) openExpenseModal(item);
        });
      });
      root.querySelectorAll(".del-inv-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const id = btn.dataset.id;
          await apiFetch(`/api/invoices/${id}`, { method: "DELETE" });
          showToast("Expense removed");
          refreshDashboard();
        });
      });
    };
    bindRowActions(wrap);
    bindRowActions(mobileList);
  }

  function renderAuditSection(anomalies, duplicates, sym) {
    const hb = document.getElementById("hypothesisBanner");
    if (anomalies.hypothesis_test) {
      const ht = anomalies.hypothesis_test;
      hb.textContent = ht.is_significant
        ? `Insight: ${anomalies.flagged_count} unusual bill(s) spotted, and spending differs noticeably across categories (p=${ht.p_value.toFixed(4)}).`
        : `Insight: ${anomalies.flagged_count} unusual bill(s) spotted across ${anomalies.total_invoices} expenses.`;
    } else {
      hb.textContent = `${anomalies.flagged_count || 0} unusual bill(s) flagged. Add more categories for cross-category insights.`;
    }

    const aList = document.getElementById("anomaliesList");
    if (!anomalies.items || !anomalies.items.length) {
      aList.innerHTML = `<p class="muted">All expenses look normal — nothing unusual detected.</p>`;
    } else {
      aList.innerHTML = anomalies.items
        .map(
          (a) => `
        <div class="audit-item">
          <div>
            <strong>${escapeHtml(a.vendor_name)}</strong>
            <span class="badge-flag" style="margin-left:0.4rem;">${escapeHtml(a.category_name)}</span>
            <div class="muted">${escapeHtml(a.invoice_date)} &bull; Higher than usual (${escapeHtml(a.reasons)})</div>
          </div>
          <div style="font-weight:800;">${sym}${Number(a.display_total).toLocaleString("en-IN", { minimumFractionDigits: 2 })}</div>
        </div>`
        )
        .join("");
    }

    const dList = document.getElementById("duplicatesList");
    if (!duplicates || !duplicates.length) {
      dList.innerHTML = `<p class="muted">No duplicate bills found.</p>`;
    } else {
      dList.innerHTML = duplicates
        .map(
          (d) => `
        <div class="audit-item">
          <div><strong>${escapeHtml(d.vendor)}</strong> &bull; ${escapeHtml(d.date)}</div>
          <div><span class="badge-flag">${d.occurrences} identical copies</span> &bull; <strong>${sym}${Number(d.display_total).toLocaleString("en-IN", { minimumFractionDigits: 2 })}</strong></div>
        </div>`
        )
        .join("");
    }
  }

  // Filter Listeners
  document.getElementById("filterSearch").addEventListener("input", (e) => {
    STATE.searchQuery = e.target.value;
    if (STATE.dashboardData) renderDashboard(STATE.dashboardData);
  });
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
    msg.textContent = `Saved: ${res.flagged} marked for review, ${res.cleared} cleared.`;
    msg.classList.remove("hidden");
    showToast("Alert flags saved");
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
    showToast("Downloaded CSV report");
  });

  document.getElementById("seedDemoBtn").addEventListener("click", async () => {
    await apiFetch("/api/workspaces/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed: true }),
    });
    refreshDashboard();
    showToast("Sample receipts loaded");
  });

  document.getElementById("clearDbBtn").addEventListener("click", async () => {
    await apiFetch("/api/workspaces/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed: false }),
    });
    refreshDashboard();
    showToast("Ledger cleared", "warn");
  });

  // TAB 4: Friendly Assistant
  const FRIENDLY_INTENT = {
    spend_query: "Spending Summary",
    top_vendors: "Top Stores",
    suspicious_invoices: "Unusual Bills",
    duplicate_invoices: "Duplicates",
    monthly_summary: "Monthly Breakdown",
    category_breakdown: "By Category",
    fallback: "Tip",
  };

  function resetChatGreeting() {
    const stream = document.getElementById("chatMessages");
    stream.innerHTML = `
      <div class="chat-bubble">
        <img src="/assets/logo.png" alt="Assistant" class="chat-avatar" />
        <div class="chat-body">Hi! Ask me anything about your expenses — like <strong>"How much did I spend on travel in October?"</strong> or <strong>"Top 5 vendors"</strong>.</div>
      </div>`;
  }

  async function sendChatQuery(queryText) {
    const stream = document.getElementById("chatMessages");
    stream.insertAdjacentHTML(
      "beforeend",
      `<div class="chat-bubble">
         <img src="/assets/user_avatar.png" alt="You" class="chat-avatar" />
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
      const label = FRIENDLY_INTENT[data.intent] || "Answer";
      stream.insertAdjacentHTML(
        "beforeend",
        `<div class="chat-bubble">
           <img src="/assets/logo.png" alt="Assistant" class="chat-avatar" />
           <div class="chat-body"><span class="chat-intent-pill">${escapeHtml(label)}</span>${escapeHtml(data.answer)}</div>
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
  setupAuthAndTopbar();
  if (STATE.token) {
    apiFetch("/api/auth/me")
      .then((r) => r.json())
      .then((me) => setSignedInState(me.username, STATE.token))
      .catch(() => setSignedOutState());
  } else {
    setSignedOutState();
  }
})();
