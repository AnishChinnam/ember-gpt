const $ = (id) => document.getElementById(id),
  r = window.run,
  live = location.port === "8762" && location.hostname === "127.0.0.1";
$("params").textContent = r.parameters.toLocaleString("en-US");
$("runtime").textContent = r.total_seconds + " s";
const points = r.points,
  x = (i) => 38 + (i * 552) / (points.length - 1),
  y = (v) => 225 - v * 34;
$("step").max = points.length - 1;
$("step").value = points.length - 1;
function plot() {
  const k = +$("step").value,
    p = points[k];
  $("score").textContent =
    "Step " + p[0] + "  /  " + p[1].toFixed(3) + "  /  " + p[2].toFixed(3);
  $("loss").innerHTML =
    [0, 2, 4, 6]
      .map(
        (v) =>
          `<path d="M38 ${y(v)}H590" stroke="#514137"/><text x="8" y="${y(v) + 5}" fill="#eee">${v}</text>`,
      )
      .join("") +
    [1, 2]
      .map(
        (j) =>
          `<g stroke="${j === 1 ? "#dbccba" : "#ff8250"}"><polyline fill="none" stroke-width="3" points="${points.map((p, i) => x(i) + "," + y(p[j])).join(" ")}"/><circle cx="${x(k)}" cy="${y(p[j])}" r="6"/></g>`,
      )
      .join("");
}
$("step").oninput = plot;
plot();
const all = [...r.unseen, ...r.training_examples, ["Alice ", "", r.sample]];
all.forEach(([q], i) =>
  $("example").add(
    new Option(i === all.length - 1 ? "Before fine-tuning" : q, i),
  ),
);
function choose() {
  const i = +$("example").value,
    [q, a, out] = all[i];
  $("question").value = q;
  $("answer").textContent = out;
  $("expected").textContent = a
    ? "Expected — " + a
    : "Raw continuation from the base model";
  $("tag").textContent =
    i < r.unseen.length
      ? "Unseen wording"
      : a
        ? "Training example"
        : "Base model";
}
$("example").onchange = choose;
choose();
$("mode").textContent = live
  ? "Run the trained checkpoint locally or inspect a recorded example."
  : "Generate answers in your browser. The tiny model mostly recalls training examples.";
$("live").hidden = false;
let worker;
function browserAnswer(text) {
  return new Promise((resolve, reject) => {
    worker ||= new Worker("worker.js");
    worker.onmessage = ({ data }) =>
      data.error ? reject(Error(data.error)) : resolve(data.answer);
    worker.onerror = () => {
      worker.terminate();
      worker = null;
      reject(Error("Model unavailable"));
    };
    worker.postMessage(text);
  });
}
$("live").onsubmit = async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector("button");
  btn.disabled = true;
  $("example").disabled = true;
  $("answer").textContent = "Generating…";
  $("expected").textContent = "";
  $("tag").textContent = "Live inference";
  try {
    if (!live) {
      $("answer").textContent =
        (await browserAnswer($("question").value)) || "No tokens generated.";
      return;
    }
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: $("question").value, mode: "chat" }),
    });
    if (!res.ok) throw Error("Use 1 to 80 UTF-8 bytes, or check the server.");
    $("answer").textContent =
      (await res.json()).answer || "No tokens generated.";
  } catch (err) {
    // The worker reports why it refused, e.g. a question over 80 UTF-8 bytes.
    $("answer").textContent =
      err instanceof TypeError || !err?.message
        ? "Use a shorter question or check the server."
        : err.message;
  } finally {
    btn.disabled = false;
    $("example").disabled = false;
  }
};
for (const [name, rows] of [
  ["Training questions", r.training_examples],
  ["New wording", r.unseen],
]) {
  const n = rows.filter(([, a, b]) => a === b).length;
  $("meter").innerHTML +=
    `<label>${name} · ${n} of ${rows.length} exact matches<meter max="${rows.length}" value="${n}"></meter></label>`;
}
