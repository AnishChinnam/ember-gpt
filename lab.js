const $ = (id) => document.getElementById(id),
  r = window.run,
  live = location.port === "8762" && location.hostname === "127.0.0.1";
$("params").textContent = r.parameters.toLocaleString("en-US");
$("runtime").textContent = r.total_seconds + " s";
let curves = "";
for (let i = 0; i < 89; i++) {
  let path = "";
  for (let j = 0; j <= 160; j++) {
    const t = (j * Math.PI) / 80,
      a = t + i * 0.015,
      rad =
        173 +
        42 * Math.sin(t * 3 + i * 0.041) +
        14 * Math.cos(t * 6 + i * 0.075) +
        i * 0.33;
    path +=
      (j ? "L" : "M") +
      (295 + rad * Math.cos(a) * 0.96).toFixed(1) +
      " " +
      (298 + rad * Math.sin(a) * 1.08).toFixed(1);
  }
  curves +=
    '<path d="' +
    path +
    'Z" stroke="hsl(' +
    (9 + i * 0.32) +
    " 100% " +
    (49 + i * 0.3) +
    '%)"/>';
}
$("fire").innerHTML =
  '<defs><radialGradient id="h"><stop stop-color="#ff4e08" stop-opacity=".52"/><stop offset="1" stop-color="#fd4000" stop-opacity="0"/></radialGradient></defs><circle cx="300" cy="300" r="295" fill="url(#h)"/><g fill="none" stroke-width="1.15">' +
  curves +
  "</g>";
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
  : "Recorded outputs from the trained model. Run the Python server for live inference.";
$("live").hidden = !live;
$("live").onsubmit = async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector("button");
  btn.disabled = true;
  $("example").disabled = true;
  $("answer").textContent = "Generating…";
  $("expected").textContent = "";
  $("tag").textContent = "Live inference";
  try {
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: $("question").value, mode: "chat" }),
    });
    $("answer").textContent =
      (await res.json()).answer || "No tokens generated.";
  } catch {
    $("answer").textContent = "Use a shorter question or check the server.";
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
