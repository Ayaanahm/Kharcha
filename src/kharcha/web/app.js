const $ = (s) => document.querySelector(s);
const fmt = (n) => n.toLocaleString("en-IN");
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const SAMPLES = [
  ["Hindi news", "प्रधानमंत्री ने कहा कि अगले साल से देश के हर ज़िले में नए अस्पताल खोले जाएंगे और ग्रामीण इलाक़ों में डॉक्टरों की संख्या बढ़ाई जाएगी।"],
  ["English", "The Prime Minister said that new hospitals will open in every district of the country from next year, and more doctors will be posted in rural areas."],
  ["Hinglish", "kal meeting mein boss ne bola ki deadline Friday tak extend ho gayi hai, so chill karo"],
  ["Tamil", "அடுத்த ஆண்டு முதல் நாட்டின் ஒவ்வொரு மாவட்டத்திலும் புதிய மருத்துவமனைகள் திறக்கப்படும் என்று பிரதமர் கூறினார்."],
];
const SPLIT_TEXT = "ज़िले में नए अस्पताल खोले जाएंगे";
let current = null, chosen = "bpe_hi_16k", timer = null;

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.json();
}

function renderPieces() {
  if (!current) return;
  const t = current.tokenizers.find((x) => x.key === chosen) || current.tokenizers[0];
  $("#piece-name").textContent = t.name;
  let html = "", k = 0;
  t.pieces.forEach((p) => {
    if (p === "") { html += `<span class="${k++ % 2 ? "b" : "a"} part" title="part of a character">&#8203;</span>`; return; }
    html += `<span class="${k++ % 2 ? "b" : "a"}">${esc(p)}</span>`;
  });
  if (t.truncated) html += `<span class="more">… and more</span>`;
  $("#pieces").innerHTML = html;
  document.querySelectorAll("#tok-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.key === t.key));
  document.querySelectorAll(".bill-row").forEach((r) => r.classList.toggle("on", r.dataset.key === t.key));
}

function renderBill() {
  const toks = current.tokenizers;
  const max = Math.max(...toks.map((t) => t.count));
  const min = Math.min(...toks.map((t) => t.count));
  $("#receipt-chars").textContent = `${fmt(current.chars)} chars · ${fmt(current.bytes)} bytes`;
  $("#bill").innerHTML = toks.map((t) => {
    const cls = ["bill-row", t.key.startsWith("bpe_hi") ? "ours" : "", t.count === max ? "worst" : ""].join(" ");
    const per = t.count ? (current.chars / t.count).toFixed(1) : "–";
    const vs = min ? (t.count / min).toFixed(1) : "–";
    return `<div class="${cls}" data-key="${t.key}">
      <div class="bill-line"><span>${esc(t.name)}</span><b>${fmt(t.count)}</b></div>
      <div class="bill-bar"><i style="width:${(100 * t.count / max).toFixed(1)}%"></i></div>
      <div class="bill-sub">${per} characters per token · ${vs}× the cheapest</div></div>`;
  }).join("");
  document.querySelectorAll(".bill-row").forEach((r) => r.addEventListener("click", () => { chosen = r.dataset.key; renderPieces(); }));
  $("#tok-tabs").innerHTML = toks.map((t) => `<button data-key="${t.key}">${esc(shortName(t))}</button>`).join("");
  document.querySelectorAll("#tok-tabs button").forEach((b) => b.addEventListener("click", () => { chosen = b.dataset.key; renderPieces(); }));
}

function shortName(t) {
  return { bytes: "Bytes", mistral_sp: "Mistral 7B", tekken: "Tekken", bpe_hi_16k_gpt2split: "GPT-2 rule" }[t.key]
    || t.name.replace("Ours, Hindi BPE ", "Ours ");
}

async function analyse() {
  const text = $("#text").value;
  current = await post("/api/tokenize", { text });
  $("#stats").textContent = `${fmt(current.words)} words`;
  renderBill();
  renderPieces();
}

function heatColor(v) {
  // one hue, light to dark, on a log scale from 1x to 12x
  const t = Math.min(1, Math.log(Math.max(v, 1)) / Math.log(12));
  const l = 96 - t * 62, s = 55 + t * 20;
  return `hsl(12 ${s}% ${l}%)`;
}

async function renderTax() {
  const d = await (await fetch("/api/tax")).json();
  const cols = ["pub:GPT-2", "pub:cl100k_base", "pub:LLAMA", "mistral_sp", "pub:Qwen", "tekken", "pub:BLOOM", "pub:MuRIL"];
  const short = { "pub:GPT-2": ["GPT-2", "2019"], "pub:cl100k_base": ["GPT-4", "cl100k_base"], "pub:LLAMA": ["Llama", "32k"],
    mistral_sp: ["Mistral 7B", "32k"], "pub:Qwen": ["Qwen", "151k"], tekken: ["Mistral NeMo", "Tekken 131k"],
    "pub:BLOOM": ["BLOOM", "250k"], "pub:MuRIL": ["MuRIL", "Indian langs"] };
  const native = { Hindi: "हिन्दी", Urdu: "اردو", Bengali: "বাংলা", Marathi: "मराठी", Gujarati: "ગુજરાતી", Punjabi: "ਪੰਜਾਬੀ",
    Odia: "ଓଡ଼ିଆ", Assamese: "অসমীয়া", Tamil: "தமிழ்", Telugu: "తెలుగు", Kannada: "ಕನ್ನಡ", Malayalam: "മലയാളം", English: "" };
  let html = `<tr><th class="lang">Language</th>${cols.map((c) => `<th>${short[c][0]}<small>${short[c][1]}</small></th>`).join("")}</tr>`;
  d.languages.forEach((lang) => {
    html += `<tr class="${lang === "Hindi" ? "hi" : ""}"><td class="lang">${lang}<small>${native[lang] || ""}</small></td>`;
    cols.forEach((c) => {
      const v = d.premium[lang][c];
      if (v == null) { html += `<td class="na">–</td>`; return; }
      const t = Math.log(Math.max(v, 1)) / Math.log(12);
      html += `<td style="background:${heatColor(v)};color:${t > 0.55 ? "#fff" : "#1c1e2b"}" title="${fmt(d.counts[lang][c])} tokens">${v.toFixed(1)}×</td>`;
    });
    html += "</tr>";
  });
  $("#heat").innerHTML = html;
  const h = d.premium.Hindi;
  $("#tax-caption").textContent = `Hindi needs ${h["pub:cl100k_base"].toFixed(1)}× as many tokens as English under GPT-4's tokenizer and ${h["pub:GPT-2"].toFixed(1)}× under GPT-2's, `
    + `but only ${h["pub:MuRIL"].toFixed(1)}× under MuRIL, which was built for Indian languages. The two Mistral columns are measured here; the others are published counts (Petrov et al., NeurIPS 2023), `
    + `and our own byte and character counts on the same text match theirs exactly.`;
}

async function renderSplit() {
  const r = await post("/api/tokenize", { text: SPLIT_TEXT });
  const get = (k) => r.tokenizers.find((t) => t.key === k);
  const show = (t, el, n) => {
    $(el).innerHTML = t.pieces.map((p) => `<span>${esc(p.replace(/^ /, " "))}</span>`).join("");
    $(n).textContent = `${t.count} tokens`;
  };
  show(get("bpe_hi_16k_gpt2split"), "#split-bad", "#split-bad-n");
  show(get("bpe_hi_16k"), "#split-good", "#split-good-n");
}

function bars(el, rows, key, digits, lowerBetter) {
  const vals = rows.map((r) => r[key]);
  const max = Math.max(...vals);
  const best = lowerBetter ? Math.min(...vals) : max;
  $(el).innerHTML = `<div class="bars">${rows.map((r) => `<div class="bar-row"><span>${esc(r.name)}</span>
    <div class="track"><div class="fill ${r[key] === best ? "best" : ""}" style="width:0" data-w="${(100 * r[key] / max).toFixed(1)}"></div></div>
    <span class="val">${digits ? r[key].toFixed(digits) : fmt(Math.round(r[key]))}</span></div>`).join("")}</div>`;
  requestAnimationFrame(() => document.querySelectorAll(`${el} .fill`).forEach((f) => (f.style.width = f.dataset.w + "%")));
}

async function renderGPT() {
  const d = await (await fetch("/api/gpt")).json();
  if (!d.rows || !d.rows.length) { $("#gpt-note").textContent = "No trained models yet."; return; }
  $("#gpt-note").textContent = d.note || "";
  bars("#chart-bpb", d.rows, "bpb", 3, true);
  bars("#chart-ctx", d.rows, "ctx_chars", 0, false);
  const meta = await (await fetch("/api/meta")).json();
  $("#gen-tok").innerHTML = meta.generators.map((k) => `<option value="${k}">${esc(d.rows.find((r) => r.key === k)?.name || k)}</option>`).join("");
  if (!meta.generators.length) $(".gen").style.display = "none";
}

async function generate() {
  $("#gen-out").textContent = "…";
  const r = await post("/api/generate", { prompt: $("#prompt").value, tokenizer: $("#gen-tok").value, seed: Math.floor(Math.random() * 1e6) });
  $("#gen-out").innerHTML = r.error ? esc(r.error) : `<b>${esc(r.prompt)}</b>${esc(r.continuation)}`;
}

$("#samples").innerHTML = SAMPLES.map(([n], i) => `<button data-i="${i}">${n}</button>`).join("");
document.querySelectorAll("#samples button").forEach((b) => b.addEventListener("click", () => { $("#text").value = SAMPLES[+b.dataset.i][1]; analyse(); }));
$("#text").value = SAMPLES[0][1];
$("#text").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(analyse, 250); });
$("#gen-go").addEventListener("click", generate);
window.kharcha = { analyse, setTokenizer: (k) => { chosen = k; renderPieces(); }, sample: (i) => { $("#text").value = SAMPLES[i][1]; return analyse(); } };
analyse(); renderTax(); renderSplit(); renderGPT();
