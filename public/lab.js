const $ = (id) => document.getElementById(id),
  r = window.run,
  live = location.port === "8762" && location.hostname === "127.0.0.1";
$("params").textContent = r.parameters.toLocaleString("en-US");
$("runtime").textContent = r.total_seconds + " s";
const points = r.points,
  last = points.length - 1,
  x = (i) => 40 + (i * 550) / last,
  // Loss never drops below 1 nat per byte here, so start the axis there.
  y = (v) => 16 + (6 - v) * 40;
$("step").max = last;
$("step").value = last;
function plot() {
  const k = +$("step").value,
    p = points[k],
    label =
      "Step " +
      p[0].toLocaleString("en-US") +
      " · training " +
      p[1].toFixed(3) +
      " · validation " +
      p[2].toFixed(3) +
      " nats per byte";
  $("score").textContent = label;
  $("step").setAttribute("aria-valuetext", label);
  $("loss").innerHTML =
    [1, 2, 3, 4, 5, 6]
      .map(
        (v) =>
          `<path d="M40 ${y(v)}H590" stroke="#3b2f28"/><text x="26" y="${y(v) + 4}" text-anchor="end">${v}</text>`,
      )
      .join("") +
    [0, last / 2, last]
      .map(
        (i, n) =>
          `<text x="${x(i)}" y="250" text-anchor="${["start", "middle", "end"][n]}">${points[i][0].toLocaleString("en-US")}${n === 2 ? " steps" : ""}</text>`,
      )
      .join("") +
    `<path class="cursor" d="M${x(k)} 16V216"/>` +
    // Draw the thin training line over the thicker validation line.
    [2, 1]
      .map(
        (j) =>
          `<g class="${j === 1 ? "train" : "valid"}"><polyline points="${points.map((p, i) => x(i) + "," + y(p[j])).join(" ")}"/><circle cx="${x(k)}" cy="${y(p[j])}" r="5"/></g>`,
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
  : "This 282K-parameter model was trained from scratch and runs in this tab, with no server. It mostly recalls its training examples.";
$("live").hidden = false;
let worker;
const startWorker = () => (worker ||= new Worker("worker.js"));
// Start downloading the 1.1 MB of weights as soon as someone reaches for the form.
if (!live)
  for (const type of ["focusin", "pointerenter"])
    $("live").addEventListener(type, startWorker, { once: true });
function browserAnswer(text) {
  return new Promise((resolve, reject) => {
    startWorker();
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
      const start = performance.now();
      $("answer").textContent =
        (await browserAnswer($("question").value)) || "No tokens generated.";
      $("expected").textContent =
        "Answered in your browser in " +
        Math.round(performance.now() - start) +
        " ms";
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
