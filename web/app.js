/* Long-Wait Pets · static front end. No build step, no server, no tracking.
 * Data files (made by the Kaggle notebook): data/pets.json, data/model.json, data/metrics.json, photos/*.jpg
 */
"use strict";

const STORE_KEY = "lwp.sponsorships.v1";
const CURRENCY = "RM";
const state = { pets: [], model: null, metrics: null, type: "all", st: "all", sort: "risk" };

/* ---------- Payment hook ----------
 * Every payment goes through PaymentProvider.charge(). This demo uses a simulated provider:
 * nothing leaves the browser and no money moves. To go live, replace SimulatedProvider with one that
 * asks a small server endpoint (for example a Cloudflare Pages Function) to create a checkout session
 * with the shelter's payment gateway, then confirms the result. The rest of the app does not change.
 */
const SimulatedProvider = {
  name: "Simulated",
  async charge({ amount, petId, recurring }) {
    await new Promise((r) => setTimeout(r, 900));
    if (!(amount > 0)) return { ok: false, error: "Enter an amount above zero." };
    const ref = "SIM-" + Date.now().toString(36).toUpperCase() + "-" + petId.slice(0, 4).toUpperCase();
    return { ok: true, ref, amount, recurring };
  },
};
const PaymentProvider = SimulatedProvider;

/* ---------- Helpers ---------- */
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const money = (n) => `${CURRENCY} ${Math.round(n).toLocaleString()}`;
const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
const ageText = (m) => (m < 12 ? `${m} month${m === 1 ? "" : "s"}` : `${Math.floor(m / 12)} yr${m >= 24 ? "s" : ""}${m % 12 ? ` ${m % 12} mo` : ""}`);
const callName = (p) => (p.name && p.name !== "No name yet" ? p.name : "this pet");
const bandClass = (b) => (b || "").toLowerCase().replace(/\s+/g, "-");

function loadSponsorships() {
  try { return JSON.parse(localStorage.getItem(STORE_KEY)) || []; } catch { return []; }
}
function saveSponsorships(list) { localStorage.setItem(STORE_KEY, JSON.stringify(list)); }
function raisedFor(petId) { return loadSponsorships().filter((s) => s.petId === petId).reduce((a, s) => a + s.amount, 0); }

async function getJSON(path) {
  const r = await fetch(path, { cache: "no-cache" });
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

/* ---------- Browser model (same maths as the notebook's logistic regression) ---------- */
function scoreListing(model, x) {
  let z = model.intercept;
  for (const f of model.numeric) {
    let v = Number(x[f.name]) || 0;
    if (f.transform === "log1p") v = Math.log1p(Math.max(v, 0));
    z += f.coef * ((v - f.mean) / f.std);
  }
  for (const f of model.categorical) z += f.coef[String(x[f.name])] ?? 0;
  return 1 / (1 + Math.exp(-z));
}

/* ---------- Stats ---------- */
function renderStats() {
  const all = loadSponsorships();
  $("#stat-pets").textContent = state.pets.length;
  $("#stat-raised").textContent = money(all.reduce((a, s) => a + s.amount, 0));
  $("#stat-sponsors").textContent = all.length;
}

/* ---------- Grid ---------- */
function filteredPets() {
  let list = state.pets.filter((p) => (state.type === "all" || p.type === state.type) && (state.st === "all" || p.state === state.st));
  const need = (p) => p.goal - raisedFor(p.id);
  if (state.sort === "risk") list.sort((a, b) => b.risk - a.risk);
  if (state.sort === "need") list.sort((a, b) => need(b) - need(a));
  if (state.sort === "age") list.sort((a, b) => b.ageMonths - a.ageMonths);
  return list;
}

function photoHTML(p, cls = "photo") {
  const initial = esc((p.name || "?").trim().charAt(0).toUpperCase());
  return p.photo
    ? `<div class="${cls} photo"><img src="${esc(p.photo)}" alt="Photo of ${esc(p.name)}" loading="lazy" onerror="this.remove()"></div>`
    : `<div class="${cls} photo" aria-hidden="true">${initial}</div>`;
}

function renderGrid() {
  const grid = $("#grid");
  const list = filteredPets();
  if (!list.length) { grid.innerHTML = `<p class="muted">No pets match these filters.</p>`; return; }
  grid.innerHTML = list.map((p) => {
    const raised = Math.min(raisedFor(p.id), p.goal);
    return `<button class="card" data-id="${esc(p.id)}" aria-label="${esc(p.name)}, ${esc(p.type)}, ${pct(p.risk)} chance of a long wait">
      ${photoHTML(p)}
      <div class="card-body">
        <div class="card-title"><strong>${esc(p.name)}</strong><span class="badge ${bandClass(p.riskBand)}">${esc(p.riskBand)} wait risk</span></div>
        <div class="meta">${esc(p.type)} · ${esc(ageText(p.ageMonths))} · ${esc(p.state)}</div>
        <div class="reasons">${p.reasons.length ? "Slowing adoption: " + p.reasons.map(esc).join(" · ") : ""}</div>
        <div class="progress"><div style="width:${(100 * raised) / p.goal}%"></div></div>
        <div class="progress-label">${money(raised)} of ${money(p.goal)} goal</div>
      </div>
    </button>`;
  }).join("");
}

/* ---------- Pet dialog + sponsorship ---------- */
function openPet(id) {
  const p = state.pets.find((x) => x.id === id);
  if (!p) return;
  const dlg = $("#pet-dialog");
  const raised = raisedFor(p.id);
  $("#dlg-body").innerHTML = `
    ${photoHTML(p, "dlg-photo")}
    <div class="dlg-content">
      <h2 id="dlg-name">${esc(p.name)}</h2>
      <div class="meta">${esc(p.breed)} ${esc(p.type.toLowerCase())} · ${esc(p.gender)} · ${esc(ageText(p.ageMonths))} · ${esc(p.state)}</div>
      <div class="facts">
        <div><b>Vaccinated</b>${esc(p.vaccinated)}</div>
        <div><b>Neutered or spayed</b>${esc(p.sterilized)}</div>
        <div><b>Health</b>${esc(p.health)}</div>
        <div><b>Adoption fee</b>${p.fee ? money(p.fee) : "Free"}</div>
      </div>
      <p>${esc(p.description) || '<span class="muted">No description on the listing yet.</span>'}</p>
      <div class="why"><strong>${pct(p.risk)} predicted chance of waiting 100+ days.</strong>
        ${p.reasons.length ? `What's working against ${esc(callName(p))}: ${p.reasons.map(esc).join(", ").toLowerCase()}.` : ""}</div>
      <div class="progress"><div id="dlg-bar" style="width:${Math.min(100, (100 * raised) / p.goal)}%"></div></div>
      <div class="progress-label"><span id="dlg-raised">${money(raised)}</span> of ${money(p.goal)} raised. The goal covers vaccines, food and boosted promotion for about 3 months.</div>
      <form class="sponsor-form" id="sponsor-form">
        <h3 style="margin-top:16px">Sponsor ${esc(callName(p))}</h3>
        <div class="amounts" role="group" aria-label="Amount">
          ${[10, 25, 50].map((a, i) => `<button type="button" data-amt="${a}" class="${i === 1 ? "on" : ""}">${money(a)}</button>`).join("")}
          <button type="button" data-amt="custom">Other</button>
        </div>
        <label id="custom-wrap" hidden>Amount (${CURRENCY}) <input type="number" min="1" max="10000" id="custom-amt" value="15"></label>
        <label><input type="checkbox" id="monthly"> Make it monthly until ${esc(callName(p))} is adopted</label>
        <label>Your name (optional, shown to the rescuer) <input type="text" id="sponsor-name" maxlength="40"></label>
        <button class="btn primary" type="submit" id="pay-btn">Sponsor ${money(25)} (simulated)</button>
        <p class="sim-note">Demo checkout. No card is asked for and no money moves.</p>
      </form>
      <div id="sponsor-result"></div>
    </div>`;
  let amount = 25;
  const form = $("#sponsor-form", dlg);
  const payBtn = $("#pay-btn", dlg);
  const setLabel = () => { payBtn.textContent = `Sponsor ${money(amount)}${$("#monthly", dlg).checked ? " a month" : ""} (simulated)`; };
  form.querySelectorAll(".amounts button").forEach((b) => b.addEventListener("click", () => {
    form.querySelectorAll(".amounts button").forEach((x) => x.classList.remove("on"));
    b.classList.add("on");
    const custom = b.dataset.amt === "custom";
    $("#custom-wrap", dlg).hidden = !custom;
    amount = custom ? Number($("#custom-amt", dlg).value) : Number(b.dataset.amt);
    setLabel();
  }));
  $("#custom-amt", dlg).addEventListener("input", (e) => { amount = Number(e.target.value); setLabel(); });
  $("#monthly", dlg).addEventListener("change", setLabel);
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    payBtn.disabled = true; payBtn.textContent = "Processing…";
    const recurring = $("#monthly", dlg).checked;
    const res = await PaymentProvider.charge({ amount, petId: p.id, recurring });
    if (!res.ok) { payBtn.disabled = false; setLabel(); $("#sponsor-result", dlg).textContent = res.error; return; }
    const list = loadSponsorships();
    list.push({ petId: p.id, petName: p.name, amount, recurring, name: $("#sponsor-name", dlg).value.trim(), ref: res.ref, at: new Date().toISOString() });
    saveSponsorships(list);
    const nowRaised = raisedFor(p.id);
    $("#dlg-bar", dlg).style.width = `${Math.min(100, (100 * nowRaised) / p.goal)}%`;
    $("#dlg-raised", dlg).textContent = money(nowRaised);
    form.remove();
    $("#sponsor-result", dlg).innerHTML = `<div class="receipt"><strong>Thank you! ${money(amount)}${recurring ? " a month" : ""} for ${esc(callName(p))}.</strong>
      <div class="muted">Reference ${esc(res.ref)} · ${esc(PaymentProvider.name)} payment</div>
      <p style="margin:8px 0 0">The rescuer is told a sponsor stepped in, and ${esc(callName(p))} gets boosted placement on the adoption site.</p></div>`;
    renderStats(); renderGrid(); renderMine();
  });
  dlg.showModal();
}

/* ---------- Rescuer checker ---------- */
function readForm() {
  const f = $("#checker-form");
  const v = (n) => f.elements[n].value;
  const words = v("Description").trim().split(/\s+/).filter(Boolean).length;
  return {
    Type: v("Type"), Age: Number(v("Age")), Gender: v("Gender"), MaturitySize: v("MaturitySize"), FurLength: v("FurLength"),
    Health: v("Health"), Vaccinated: v("Vaccinated"), Dewormed: v("Dewormed"), Sterilized: v("Sterilized"),
    Quantity: Number(v("Quantity")), Fee: Number(v("Fee")), PhotoAmt: Number(v("PhotoAmt")), desc_words: words,
    has_name: f.elements.has_name.checked ? 1 : 0, is_mixed: f.elements.is_mixed.checked ? 1 : 0, has_video: f.elements.has_video.checked ? 1 : 0,
  };
}

function renderChecker() {
  if (!state.model) return;
  const x = readForm();
  const p = scoreListing(state.model, x);
  $("#risk-value").textContent = pct(p);
  $("#gauge-fill").style.left = `calc(${Math.min(99, p * 100)}% - 3px)`;
  const base = state.model.baseRate;
  $("#risk-compare").textContent = `An average listing has a ${pct(base)} chance. This one is ${p > base * 1.15 ? "above" : p < base * 0.85 ? "below" : "close to"} average.`;
  const ideas = [
    { label: "Add more photos (at least 5)", change: { PhotoAmt: Math.max(x.PhotoAmt, 5) }, when: x.PhotoAmt < 5 },
    { label: "Write a longer description (80+ words about personality and habits)", change: { desc_words: Math.max(x.desc_words, 80) }, when: x.desc_words < 80 },
    { label: "Give the pet a name", change: { has_name: 1 }, when: !x.has_name },
    { label: "Add a short video", change: { has_video: 1 }, when: !x.has_video },
    { label: "Lower or waive the adoption fee", change: { Fee: 0 }, when: x.Fee > 0 },
    { label: "List each pet on its own", change: { Quantity: 1 }, when: x.Quantity > 1 },
  ].filter((i) => i.when).map((i) => ({ ...i, gain: p - scoreListing(state.model, { ...x, ...i.change }) }))
    .filter((i) => i.gain > 0.002).sort((a, b) => b.gain - a.gain).slice(0, 4);
  $("#tips").innerHTML = ideas.length
    ? ideas.map((i) => `<li>${esc(i.label)}: about <strong>${(i.gain * 100).toFixed(1)} points</strong> lower risk</li>`).join("")
    : `<li>This listing already does the things the model rewards.</li>`;
}

/* ---------- How it works ---------- */
function renderHow() {
  const m = state.metrics;
  if (!m) { $("#how-lead").textContent = "Results not loaded."; return; }
  const g = m.models.gbm, lr = m.models.lr;
  $("#how-lead").textContent = `We trained on ${m.dataset.listings.toLocaleString()} past PetFinder.my listings from ${m.dataset.rescuers.toLocaleString()} rescuers. ` +
    `${pct(m.dataset.baseRate)} of them waited 100+ days. Testing used ${m.validation.scheme.replace("StratifiedGroupKFold", "cross-validation")}, so the model is always scored on rescuers it never saw.`;
  const cards = [
    [g.auc.mean.toFixed(3), `ROC-AUC (± ${g.auc.std.toFixed(3)} across folds). 0.5 is a coin flip.`],
    [pct(g.precisionTop.mean), `of the top ${pct(m.validation.topShare)} the model picks really waited 100+ days, against ${pct(m.dataset.baseRate)} overall.`],
    [`${m.liftTop.toFixed(1)}×`, `better than picking pets at random for the sponsor page.`],
    [lr.auc.mean.toFixed(3), `ROC-AUC of the small model that runs in your browser.`],
    [m.qwk.mean.toFixed(3), `quadratic weighted kappa on the full 0-4 adoption-speed scale.`],
    [`${(m.naiveSplitAuc - m.groupedSplitAuc >= 0 ? "+" : "") + (m.naiveSplitAuc - m.groupedSplitAuc).toFixed(3)}`, `how much a careless split that mixes rescuers would have overstated AUC. We report the honest number.`],
  ];
  $("#metric-cards").innerHTML = cards.map(([v, t]) => `<div class="metric"><span>${esc(v)}</span><small>${esc(t)}</small></div>`).join("");

  // Calibration chart as inline SVG
  const W = 300, H = 220, P = 32;
  const sx = (v) => P + v * (W - P - 10), sy = (v) => H - P - v * (H - P - 10);
  const pts = m.calibration.map((c) => `<circle cx="${sx(c.predicted)}" cy="${sy(c.observed)}" r="${Math.max(3, Math.min(9, Math.sqrt(c.n) / 4))}" fill="#c46b4f" opacity="0.85"><title>${pct(c.predicted)} predicted, ${pct(c.observed)} observed, ${c.n} pets</title></circle>`).join("");
  const line = m.calibration.map((c, i) => `${i ? "L" : "M"}${sx(c.predicted)},${sy(c.observed)}`).join(" ");
  $("#calib-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Calibration chart">
    <line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#bbb" stroke-dasharray="4 4"/>
    <line x1="${P}" y1="${H - P}" x2="${W - 10}" y2="${H - P}" stroke="#999"/><line x1="${P}" y1="10" x2="${P}" y2="${H - P}" stroke="#999"/>
    <path d="${line}" fill="none" stroke="#c46b4f" stroke-width="2"/>${pts}
    <text x="${W / 2}" y="${H - 6}" font-size="11" text-anchor="middle" fill="#776c64">Predicted chance</text>
    <text x="10" y="${H / 2}" font-size="11" text-anchor="middle" fill="#776c64" transform="rotate(-90 10 ${H / 2})">Really waited</text>
    ${[0, 0.5, 1].map((t) => `<text x="${sx(t)}" y="${H - P + 13}" font-size="10" text-anchor="middle" fill="#999">${t * 100}%</text>`).join("")}
  </svg>`;

  const maxShare = Math.max(...m.drivers.map((d) => d.share), 0.01);
  $("#drivers").innerHTML = m.drivers.map((d) => `<div class="bar-row"><span>${esc(d.factor)}</span><div class="bar" style="width:${(100 * d.share) / maxShare}%"></div><span>${pct(d.share)}</span></div>`).join("");
  $("#slices tbody").innerHTML = m.slices.map((s) => `<tr><td>${esc(s.group)}</td><td>${s.pets.toLocaleString()}</td><td>${pct(s.long_wait_rate)}</td><td>${s.auc.toFixed(3)}</td></tr>`).join("");
}

async function renderWeight() {
  // Rough page weight from the resources this browser actually loaded.
  if (!performance.getEntriesByType) return;
  const entries = performance.getEntriesByType("resource").concat(performance.getEntriesByType("navigation"));
  const bytes = entries.reduce((a, e) => a + (e.transferSize || e.encodedBodySize || 0), 0);
  if (bytes > 0) {
    const gb = (bytes * 1000) / 1e9;
    $("#weight-line").textContent = `This visit loaded about ${(bytes / 1e6).toFixed(2)} MB, so 1,000 visitors use about ${gb.toFixed(2)} GB. Static hosting on the free plan has no bandwidth charge.`;
  }
}

/* ---------- My sponsorships ---------- */
function renderMine() {
  const list = loadSponsorships();
  $("#mine-list").innerHTML = list.length
    ? list.slice().reverse().map((s) => `<div class="mine-item"><span><strong>${esc(s.petName)}</strong> · ${money(s.amount)}${s.recurring ? " a month" : ""}</span><span class="muted">${esc(s.ref)} · ${new Date(s.at).toLocaleString()}</span></div>`).join("")
    : `<p class="muted">No sponsorships yet.</p>`;
}

/* ---------- Boot ---------- */
async function boot() {
  try {
    [state.pets, state.model, state.metrics] = await Promise.all([getJSON("data/pets.json"), getJSON("data/model.json"), getJSON("data/metrics.json")]);
  } catch (e) {
    $("#grid").innerHTML = `<p class="muted">Couldn't load the pet data (${esc(e.message)}). If you opened this file directly, run a local server instead: <code>python3 -m http.server</code></p>`;
    return;
  }
  if (state.metrics && state.metrics.sample) $("#sample-note").hidden = false;
  const states = [...new Set(state.pets.map((p) => p.state).filter(Boolean))].sort();
  $("#filter-state").insertAdjacentHTML("beforeend", states.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join(""));

  document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".seg button").forEach((x) => x.classList.remove("on"));
    b.classList.add("on"); state.type = b.dataset.type; renderGrid();
  }));
  $("#filter-state").addEventListener("change", (e) => { state.st = e.target.value; renderGrid(); });
  $("#sort").addEventListener("change", (e) => { state.sort = e.target.value; renderGrid(); });
  $("#grid").addEventListener("click", (e) => { const c = e.target.closest(".card"); if (c) openPet(c.dataset.id); });
  $("#checker-form").addEventListener("input", renderChecker);
  $("#clear-mine").addEventListener("click", () => { saveSponsorships([]); renderStats(); renderGrid(); renderMine(); });

  renderStats(); renderGrid(); renderChecker(); renderHow(); renderMine();
  setTimeout(renderWeight, 1500);
}
document.addEventListener("DOMContentLoaded", boot);
