const $ = (id) => document.getElementById(id);
const LABELS = { scam: "This looks like a scam", suspicious: "Be careful, something is wrong here", safe: "No sign of a scam found" };
const EXAMPLES = {
  "Electricity": "Dear Consumer, your electricity power will be disconnected tonight at 9.30 pm because your previous month bill was not updated. Please immediately contact our electricity officer 9876543210.",
  "Hinglish": "Sir payment ke liye ye QR scan karo, scan karte hi aapke account me 15000 paise aa jayenge. Phir PIN daalo aur paise receive karo",
  "Genuine OTP": "123456 is your OTP for login to HDFC Bank NetBanking. Valid for 5 mins. Do not share this OTP with anyone. -HDFC Bank",
};

function setStatus(text, kind = "") {
  $("status").textContent = text;
  $("status").className = "status " + kind;
}

function item(text, quote = "") {
  const node = document.createElement("li");
  if (quote) {
    const mark = document.createElement("mark");
    mark.textContent = quote;
    node.append(mark, " ");
  }
  node.append(text);
  return node;
}

function show(verdict) {
  $("nothing").hidden = true;
  $("verdict").hidden = false;
  $("label").textContent = LABELS[verdict.label];
  $("label").className = verdict.label === "safe" ? "" : "bad";
  $("kind").textContent = [verdict.scam_title_en, verdict.scam_title_hi].filter(Boolean).join(" · ");
  $("english").textContent = verdict.explanation_en;
  $("hindi").textContent = verdict.explanation_hi;
  $("flagbox").hidden = !verdict.red_flags.length;
  $("flags").replaceChildren(...verdict.red_flags.map((flag) => item(flag.reason_en, flag.quote)));
  $("advice").replaceChildren(...verdict.advice_en.map((text) => item(text)));
  $("method").textContent = [verdict.method === "rules" ? "Checked with rules." : "Checked with rules and a language model.", verdict.note].filter(Boolean).join(" ");
}

async function send(url, options) {
  $("check").disabled = true;
  setStatus("Checking", "busy");
  try {
    const reply = await fetch(url, options);
    const body = await reply.json();
    if (!reply.ok) throw new Error(typeof body.detail === "string" ? body.detail : "Please paste a message with at most 5000 letters.");
    if (body.extracted_text) $("text").value = body.extracted_text;
    show(body.verdict || body);
    setStatus("");
  } catch (error) {
    setStatus(error.message, "error");
  }
  $("check").disabled = false;
}

function check() {
  if (!$("text").value.trim()) return setStatus("Please paste a message first.", "error");
  return send("/check", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: $("text").value }) });
}

$("check").addEventListener("click", check);
$("file").addEventListener("change", () => {
  const form = new FormData();
  form.append("file", $("file").files[0]);
  $("file").value = "";
  send("/check/image", { method: "POST", body: form });
});
$("examples").replaceChildren(...Object.entries(EXAMPLES).map(([name, text]) => {
  const button = document.createElement("button");
  button.className = "quiet";
  button.textContent = name;
  button.addEventListener("click", () => { $("text").value = text; check(); });
  return button;
}));
fetch("/health").then((reply) => reply.json()).then((state) => { $("choose").hidden = !state.llm; });
