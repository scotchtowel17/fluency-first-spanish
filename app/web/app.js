"use strict";
// Build-free SPA. Talks to the REST API the backend exposes (app/api/main.py).
// State machine: welcome -> onboarding -> placement -> session/production/dashboard.

const state = { learnerId: null, currentItem: null, shownAt: null, placement: null };

const $ = (sel) => document.querySelector(sel);
const el = (tag, attrs = {}, html = "") => {
  const n = document.createElement(tag);
  Object.entries(attrs).forEach(([k, v]) => (k === "class" ? (n.className = v) : n.setAttribute(k, v)));
  if (html) n.innerHTML = html;
  return n;
};

async function api(method, path, body) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body) opts.body = JSON.stringify(body);
  const res = await fetch(path, opts);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${method} ${path} -> ${res.status}: ${txt}`);
  }
  return res.json();
}

function showScreen(name) {
  document.querySelectorAll(".screen").forEach((s) => s.classList.add("hidden"));
  $(`#screen-${name}`).classList.remove("hidden");
  document.querySelectorAll(".navbtn").forEach((b) =>
    b.classList.toggle("active", b.dataset.screen === name)
  );
}

// ---------------- Welcome / Onboarding ----------------
$("#start-btn").addEventListener("click", () => showScreen("onboarding"));

$("#onboarding-next").addEventListener("click", async () => {
  const domains = [...document.querySelectorAll("#screen-onboarding .chk input:checked")].map((c) => c.value);
  const payload = {
    dialect: $("#f-dialect").value,
    formality: $("#f-formality").value,
    domains: domains.length ? domains : ["general"],
    ideal_l2_self: $("#f-vision").value || "",
    production_onset: $("#f-onset").value,
  };
  const out = await api("POST", "/api/onboarding", payload);
  state.learnerId = out.learner_id;
  $("#learner-tag").textContent = `learner: ${out.learner_id}`;
  $("#nav").classList.remove("hidden");
  showScreen("placement");
  loadPlacementNext();
});

// ---------------- Placement (EI + C-test) ----------------
async function loadPlacementNext() {
  const out = await api("GET", `/api/placement/${state.learnerId}/next`);
  const box = $("#placement-item");
  $("#placement-progress").innerHTML = out.done
    ? ""
    : `<span class="pill">item ${out.index + 1} / ${out.total}</span><span class="pill">${out.item.item_type}</span>`;
  if (out.done) {
    box.classList.add("hidden");
    const r = out.result;
    const rbox = $("#placement-result");
    rbox.classList.remove("hidden");
    rbox.innerHTML = `<div class="card"><h3>Placed</h3>
      <p>Elicited imitation: <b>${pct(r.ei_score)}</b> · C-test: <b>${pct(r.c_test_score)}</b></p>
      <p>Estimated level: <span class="bigstat">${r.estimated_cefr}</span></p>
      <p class="hint">This seeds your ability estimate. It is a measured proxy, not a final verdict.</p>
      <button class="primary" id="to-session">Start first session</button></div>`;
    $("#to-session").addEventListener("click", () => { showScreen("session"); loadSessionNext(); });
    return;
  }
  box.classList.remove("hidden");
  const it = out.item;
  box.innerHTML = `<div class="prompt">${escapeHtml(it.prompt)}</div>`;
  const input = el("input", { type: "text", id: "placement-input", placeholder: "Type your answer..." });
  const submit = el("button", { class: "primary" }, "Submit");
  submit.addEventListener("click", async () => {
    await api("POST", `/api/placement/${state.learnerId}/respond`, {
      item_id: it.id, response: $("#placement-input").value,
    });
    loadPlacementNext();
  });
  box.appendChild(input);
  box.appendChild(submit);
  input.focus();
}

// ---------------- Session / Practice ----------------
async function loadSessionNext() {
  $("#session-feedback").classList.add("hidden");
  let out;
  try {
    out = await api("GET", `/api/session/${state.learnerId}/next`);
  } catch (e) {
    $("#session-item").innerHTML = `<p class="notice">${escapeHtml(e.message)}</p>`;
    return;
  }
  if (out.done) {
    $("#session-item").innerHTML = `<p>Nothing due right now. Great work — check your progress.</p>`;
    $("#session-meta").innerHTML = "";
    return;
  }
  state.currentItem = out.item;
  state.shownAt = Date.now();
  const it = out.item;
  $("#session-meta").innerHTML =
    `<span class="pill ${out.kind}">${out.kind.replace("_", " ")}</span>` +
    `<span class="pill">${it.skill}</span><span class="pill">${it.item_type}</span>` +
    (out.predicted_success != null ? `<span class="pill">target≈85% · pred ${pct(out.predicted_success)}</span>` : "") +
    (it.planning_time_s ? `<span class="pill">planning ${it.planning_time_s}s</span>` : "") +
    (it.time_limit_s ? `<span class="pill timer">limit ${it.time_limit_s}s</span>` : "");
  $("#session-meta").title = out.reason || "";

  const box = $("#session-item");
  box.innerHTML = `<div class="prompt">${escapeHtml(it.prompt)}</div>`;
  if (it.cue) {
    if (it.cue.cue_type === "image") box.appendChild(el("div", { class: "cue-image" }, emojiFor(it.cue.content)));
    else box.appendChild(el("div", { class: "cue-gloss" }, escapeHtml(it.cue.content)));
  }
  if (it.item_type === "minimal_pair" && it.options) {
    it.options.forEach((opt) => {
      const b = el("button", { class: "secondary" }, escapeHtml(opt));
      b.style.margin = "6px";
      b.addEventListener("click", () => submitAttempt(opt));
      box.appendChild(b);
    });
  } else {
    const input = el("input", { type: "text", id: "session-input", placeholder: "Your answer in Spanish..." });
    const submit = el("button", { class: "primary" }, "Submit");
    submit.addEventListener("click", () => submitAttempt($("#session-input").value));
    box.appendChild(input);
    box.appendChild(submit);
    input.focus();
    input.addEventListener("keydown", (e) => { if (e.key === "Enter") submitAttempt(input.value); });
  }
}

async function submitAttempt(response) {
  const it = state.currentItem;
  const latency = Date.now() - state.shownAt;
  const out = await api("POST", `/api/session/${state.learnerId}/attempt`, {
    item_id: it.id, response, latency_ms: latency, planning_time_used_s: 0,
  });
  const fb = $("#session-feedback");
  fb.classList.remove("hidden");
  const cls = out.correct ? "good" : (out.feedback ? out.feedback.cf_type : "none");
  fb.className = `feedback ${cls}`;
  let html = out.correct
    ? `<p><span class="correct-mark">✓ Correct.</span> ${out.expected_hint || ""}</p>`
    : `<p><span class="wrong-mark">✗ Not quite.</span> ${out.expected_hint || ""}</p>`;
  html += `<p class="hint">KC <code>${out.kc_id}</code> mastery: ${pct(out.pre_mastery)} → <b>${pct(out.post_mastery)}</b>${out.mastered ? " · <span class='correct-mark'>mastered</span>" : ""}${out.was_slip ? " · <span class='notice'>slip (not a re-teach)</span>" : ""}</p>`;
  if (out.feedback && out.feedback.cf_type !== "none") {
    html += `<p><b>Focused correction (${out.feedback.cf_type}):</b> ${escapeHtml(out.feedback.message)}</p>`;
    if (out.feedback.requires_reproduction)
      html += `<p class="hint">${escapeHtml(out.feedback.reproduction_prompt || "Now re-produce the corrected form.")}</p>`;
  }
  html += `<button class="primary" id="next-item">Next</button>`;
  fb.innerHTML = html;
  $("#next-item").addEventListener("click", loadSessionNext);
}

// ---------------- Production / Speak ----------------
async function loadProductionSetup() {
  const out = await api("GET", `/api/production/${state.learnerId}/tasks`);
  const box = $("#production-setup");
  box.classList.remove("hidden");
  $("#production-task").classList.add("hidden");
  $("#production-debrief").classList.add("hidden");
  box.innerHTML = `<label>Choose a can-do task</label>`;
  const sel = el("select", { id: "prod-task" });
  out.tasks.forEach((t) => sel.appendChild(el("option", { value: t.kc_id }, escapeHtml(t.label))));
  box.appendChild(sel);
  const caf = el("select", { id: "prod-caf" });
  ["fluency", "accuracy", "complexity"].forEach((c) => caf.appendChild(el("option", { value: c }, `target: ${c}`)));
  box.appendChild(el("label", {}, "CAF target (one dimension per task)"));
  box.appendChild(caf);
  const go = el("button", { class: "primary" }, "Begin task");
  go.addEventListener("click", startProduction);
  box.appendChild(go);
}

async function startProduction() {
  const out = await api("POST", `/api/production/${state.learnerId}/start`, {
    can_do_kc: $("#prod-task").value, caf_target: $("#prod-caf").value,
  });
  state.currentItem = out.item;
  const box = $("#production-task");
  box.classList.remove("hidden");
  box.innerHTML = `<div class="prompt">${escapeHtml(out.item.prompt)}</div>
    <div class="meta-row">
      <span class="pill">${out.item.planning_time_s ? "planning " + out.item.planning_time_s + "s" : "no planning (fluency)"}</span>
      <span class="pill timer">~${out.item.time_limit_s}s</span>
    </div>
    <p class="hint">Type your spontaneous response (transcribed speech stands in for audio in this slice).
      You will not be interrupted.</p>`;
  const ta = el("textarea", { id: "prod-response", rows: "4", placeholder: "Habla / escribe en español..." });
  const submit = el("button", { class: "primary" }, "Submit response");
  submit.addEventListener("click", () => submitProduction(out.item.id));
  box.appendChild(ta);
  box.appendChild(submit);
}

async function submitProduction(itemId) {
  const out = await api("POST", `/api/production/${state.learnerId}/submit`, {
    item_id: itemId, transcript: $("#prod-response").value,
  });
  const fm = out.fluency_metrics;
  const db = $("#production-debrief");
  db.classList.remove("hidden");
  db.className = `feedback ${out.debrief ? out.debrief.cf_type : "none"}`;
  let html = `<h3>Debrief (post-task focus-on-form)</h3>
    <p>Communicative success: <b>${pct(out.communication_score)}</b></p>
    <div class="meta-row">
      <span class="pill">artic. rate ${fm.articulation_rate.toFixed(2)} syll/s</span>
      <span class="pill">mean run ${fm.mean_length_of_run.toFixed(1)}</span>
      <span class="pill">mid-clause pauses ${pct(fm.mid_clause_pause_ratio)}</span>
      <span class="pill">filled ${pct(fm.filled_pause_ratio)}</span>
    </div>`;
  if (out.debrief && out.debrief.cf_type !== "none") {
    html += `<p><b>One focused correction (${out.debrief.cf_type}):</b> ${escapeHtml(out.debrief.message)}</p>`;
    html += `<label>Re-produce the corrected form (modified-output loop)</label>`;
    html += `<input type="text" id="reproduce-input" placeholder="..."/><button class="primary" id="reproduce-btn">Submit reproduction</button>`;
  } else {
    html += `<p class="hint">No focused correction needed — message came across.</p>`;
  }
  db.innerHTML = html;
  if (out.debrief && out.debrief.cf_type !== "none") {
    $("#reproduce-btn").addEventListener("click", async () => {
      const r = await api("POST", `/api/production/${state.learnerId}/reproduce`, {
        text: $("#reproduce-input").value, target_form: out.debrief.target_form,
      });
      db.innerHTML += `<p class="${r.closed ? "correct-mark" : "notice"}">${escapeHtml(r.message)}</p>`;
    });
  }
}

// ---------------- Dashboard / OLM ----------------
async function loadDashboard() {
  const d = await api("GET", `/api/dashboard/${state.learnerId}`);
  const dash = $("#dashboard");
  const canDoHtml = d.can_dos.map((c) =>
    `<div class="cando ${c.achieved ? "done" : "todo"}"><span class="check">${c.achieved ? "✓" : "○"}</span><span>${escapeHtml(c.label)}</span></div>`).join("");
  const kcHtml = d.kc_mastery.map((k) =>
    `<div class="kc-row"><span class="label">${escapeHtml(k.label)}</span>
      <span class="bar mini ${k.mastered ? "" : "warn"}"><span style="width:${Math.round(k.p_mastery * 100)}%"></span></span>
      <span>${pct(k.p_mastery)}</span></div>`).join("");
  const flags = (d.flags || []).map((f) => `<div class="flag">⚠ ${escapeHtml(f)}</div>`).join("");
  dash.innerHTML = `
    <div class="panel full">
      <h3>What you can do in Spanish</h3>
      <p class="hint">Functional can-do milestones — the primary progress signal (6.7), measured not self-reported.</p>
      ${canDoHtml || "<p class='hint'>No can-dos demonstrated yet.</p>"}
    </div>
    <div class="panel">
      <h3>Estimated level</h3>
      <div class="bigstat">${d.cefr_estimate}</div>
      <p class="hint">From EI + C-test + performance. A proxy, triangulated below.</p>
    </div>
    <div class="panel">
      <h3>Lexical coverage</h3>
      <div class="bigstat">${pct(d.coverage_pct)}</div>
      <p class="hint">Estimated share of everyday speech your known words cover (Davies; 2.4).</p>
    </div>
    <div class="panel">
      <h3>Measured fluency (speaking)</h3>
      <p>Articulation rate: <b>${d.fluency.articulation_rate.toFixed(2)}</b> syll/s</p>
      <p>Mean length of run: <b>${d.fluency.mean_length_of_run.toFixed(1)}</b> syll</p>
      <p>Mid-clause pause ratio: <b>${pct(d.fluency.mid_clause_pause_ratio)}</b> <span class="hint">(lower is better)</span></p>
      <p class="hint">Utterance fluency (Segalowitz 0.1) — not response latency.</p>
    </div>
    <div class="panel">
      <h3>Hours toward fluency</h3>
      <p class="bigstat">${d.learning_hours.toFixed(1)}h</p>
      <p class="hint">Honest FSI roadmap: ~150h simple conversations · ~300h everyday · ~600h professional (aptitude-dependent; 3.1).</p>
      <p>Input: ${d.input_hours.toFixed(1)}h</p>
    </div>
    <div class="panel full">
      <h3>Anti-gaming triangulation (0.5)</h3>
      <p class="hint">No single proxy gates progress. These move independently and are cross-checked.</p>
      <div class="triangulate">
        <div class="t"><div class="bigstat" style="font-size:1.4rem">${pct(d.triangulation.accuracy)}</div>accuracy</div>
        <div class="t"><div class="bigstat" style="font-size:1.4rem">${pct(d.triangulation.comprehension)}</div>comprehension</div>
        <div class="t"><div class="bigstat" style="font-size:1.4rem">${d.fluency.articulation_rate.toFixed(2)}</div>fluency rate</div>
        <div class="t"><div class="bigstat" style="font-size:1.4rem">${d.kc_mastered}/${d.kc_total}</div>KCs mastered</div>
      </div>
      ${flags || "<p class='hint' style='margin-top:8px'>No divergence flags (e.g. speed up + accuracy down).</p>"}
    </div>
    <div class="panel full">
      <h3>Goals</h3>
      <p><b>This week (proximal):</b> ${escapeHtml(d.proximal_goal)}</p>
      <p><b>Your vision (distal — Ideal L2 Self):</b> ${escapeHtml(d.distal_goal || "—")}</p>
    </div>
    <div class="panel full">
      <h3>Per-KC mastery (BKT)</h3>
      ${kcHtml}
    </div>`;
}

// ---------------- Speech / Pronunciation ----------------
const speechState = { recorder: null, recording: false, lastToken: null };

function loadSpeech() {
  $("#speech-feedback").classList.add("hidden");
  $("#speech-stage").classList.add("hidden");
  $("#speech-consent").classList.remove("hidden");
  if (!window.Speech) {
    $("#rec-status").textContent = "Recorder module not loaded (needs a browser with mic support).";
  }
  $("#consent-btn").onclick = async () => {
    if (!$("#consent-box").checked) { alert("Please check the consent box to continue."); return; }
    await api("POST", `/api/speech/${state.learnerId}/consent`, {
      consented: true,
      is_minor: $("#minor-box").checked,
      allow_training: $("#allow-training-box") ? $("#allow-training-box").checked : false,
    });
    $("#speech-consent").classList.add("hidden");
    $("#speech-stage").classList.remove("hidden");
    setupRecordButton();
  };
}

function setupRecordButton() {
  const btn = $("#rec-btn");
  btn.onclick = async () => {
    if (!window.Speech) { $("#rec-status").textContent = "No recorder available in this environment."; return; }
    if (!speechState.recording) {
      try {
        speechState.recorder = new window.Speech.Recorder({ highFidelity: $("#hifi-box").checked });
        await speechState.recorder.start();
        speechState.recording = true;
        btn.textContent = "■ Stop";
        btn.classList.add("recording");
        $("#rec-status").textContent = "Recording… read the prompt aloud.";
      } catch (e) {
        $("#rec-status").textContent = "Mic permission denied or unavailable: " + e.message;
      }
    } else {
      const wav = await speechState.recorder.stop();
      speechState.recording = false;
      btn.textContent = "● Record";
      btn.classList.remove("recording");
      $("#rec-status").textContent = "Analyzing…";
      const b64 = await window.Speech.blobToBase64(wav);
      const target = $("#speech-target").textContent.replace(/[«»]/g, "").trim();
      if (speechState.rerecordMode && speechState.lastToken) {
        const rr = await api("POST", `/api/speech/${state.learnerId}/rerecord`, {
          wav_base64: b64, rerecord_token: speechState.lastToken, target_text: target, dialect: "latam_general",
        });
        speechState.rerecordMode = false;
        $("#speech-feedback").innerHTML +=
          `<p class="${rr.improved ? "correct-mark" : "notice"}">${escapeHtml(rr.message)} ` +
          `(${rr.articulation_rate_before.toFixed(2)} → ${rr.articulation_rate_after.toFixed(2)} syll/s)</p>`;
      } else {
        const out = await api("POST", `/api/speech/${state.learnerId}/record`, {
          wav_base64: b64, target_text: target, dialect: "latam_general",
        });
        renderSpeechFeedback(out);
      }
      $("#rec-status").textContent = "";
    }
  };
}

function renderSpeechFeedback(out) {
  const fb = $("#speech-feedback");
  fb.classList.remove("hidden");
  fb.className = "feedback " + (out.degraded ? "none" : (out.debrief ? out.debrief.cf_type : "good"));
  const f = out.fluency, p = out.prosody;
  let html = out.degraded
    ? `<p class="notice">⚠ Couldn't analyze that clearly — try again in a quieter spot (no correction guessed).</p>`
    : `<p><b>You said:</b> «${escapeHtml(out.transcript)}»</p>`;
  html += `<div class="meta-row">
    <span class="pill">artic. rate ${f.articulation_rate.toFixed(2)} syll/s</span>
    <span class="pill">mid-clause pauses ${pct(f.mid_clause_pause_ratio)}</span>
    <span class="pill">pitch range ${p.f0_range_semitones.toFixed(1)} st${p.is_monotone ? " · monotone" : ""}</span></div>`;
  html += `<div id="pace-meter"></div><svg id="pitch-svg" viewBox="0 0 600 140" width="100%" height="140"></svg>`;
  if (out.pronunciation && out.pronunciation.contrast_outcomes.length) {
    html += `<p class="hint">Contrasts checked: ` + out.pronunciation.contrast_outcomes.map((c) =>
      `${escapeHtml(c.kc_id)} ${pct(c.score)}${c.dialect_variant_accepted ? " (variant ✓)" : ""}`).join(", ") + `</p>`;
  }
  if (out.debrief && out.debrief.cf_type !== "none") {
    html += `<p><b>One focused tip (${out.debrief.cf_type}, after-task):</b> ${escapeHtml(out.debrief.message)}</p>`;
  } else if (!out.degraded) {
    html += `<p class="correct-mark">Clear and natural — nice.</p>`;
  }
  // a re-record control is offered whenever the server returns a token (incl. the
  // degraded path, where the learner should simply try again).
  if (out.rerecord_token) html += `<div id="rerecord-mount"></div>`;
  fb.innerHTML = html;
  // visuals (from the recorder module)
  try {
    window.Speech.renderPaceMeter($("#pace-meter"), f.articulation_rate, [3.5, 5.5]);
    window.Speech.renderPitchContour($("#pitch-svg"), p.contour_times_s, p.contour_f0_hz);
    window.Speech.renderStressMarks($("#pitch-svg"), p.stress_mark_times_s, (p.contour_times_s.slice(-1)[0] || 1));
  } catch (e) { /* visuals optional */ }
  if (out.rerecord_token) {
    speechState.lastToken = out.rerecord_token;
    window.Speech.mountRerecordButton($("#rerecord-mount"), () => {
      // close the modified-output loop: next Record→Stop posts to /rerecord and compares.
      speechState.rerecordMode = true;
      $("#rec-status").textContent = "Re-record: press ● Record and say it again with the fix.";
    });
  }
}

// ---------------- nav + helpers ----------------
document.querySelectorAll(".navbtn").forEach((b) =>
  b.addEventListener("click", () => {
    const scr = b.dataset.screen;
    showScreen(scr);
    if (scr === "session") loadSessionNext();
    if (scr === "production") loadProductionSetup();
    if (scr === "speech") loadSpeech();
    if (scr === "dashboard") loadDashboard();
  })
);

function pct(x) { return x == null ? "—" : `${Math.round(x * 100)}%`; }
function escapeHtml(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function emojiFor(content) {
  const m = { casa: "🏠", agua: "💧", perro: "🐕", gato: "🐈", comida: "🍽️", café: "☕", pan: "🍞",
    mesa: "🪑", puerta: "🚪", ciudad: "🏙️", libro: "📖", amigo: "🧑‍🤝‍🧑", dinero: "💵", coche: "🚗",
    playa: "🏖️", padre: "👨", madre: "👩" };
  const key = (content || "").replace("img:", "");
  return m[key] || "🖼️";
}
