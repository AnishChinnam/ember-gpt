// Single-token decoder with per-layer key/value caches.
let weights;
function load() {
  const get = (path) =>
    fetch(path).then((r) => {
      if (r.ok === false) throw Error(path + " returned " + r.status);
      return r;
    });
  weights ||= Promise.all([
    get("layout.json").then((r) => r.json()),
    get("ember.bin").then((r) => r.arrayBuffer()),
  ])
    .then(([index, b]) =>
      Object.fromEntries(
        Object.entries(index).map(([k, [i, n]]) => [
          k,
          new Float32Array(b, 4 * i, n),
        ]),
      ),
    )
    .catch(() => {
      weights = null; // let the next question retry the download
      throw Error("Could not load the model weights. Try again.");
    });
  return weights;
}
load();
function decode(w, text) {
  const bytes = new TextEncoder().encode(text.trim());
  if (!bytes.length || bytes.length > 80)
    throw Error("Use 1 to 80 UTF-8 bytes.");
  const ids = [...new TextEncoder().encode("Q: " + text.trim() + "\nA: ")],
    result = [];
  const vec = (n, f) => Float64Array.from({ length: n }, (_, i) => f(i));
  function linear(x, k) {
    const a = w[k + ".weight"],
      b = w[k + ".bias"];
    return vec(a.length / x.length, (i) => {
      let z = b?.[i] || 0;
      for (let j = 0; j < x.length; j++) z += a[i * x.length + j] * x[j];
      return z;
    });
  }
  function norm(x, k) {
    const m = x.reduce((a, b) => a + b) / 96,
      s = Math.sqrt(x.reduce((a, b) => a + (b - m) ** 2, 0) / 96 + 1e-5);
    return x.map(
      (v, i) => ((v - m) / s) * w[k + ".weight"][i] + w[k + ".bias"][i],
    );
  }
  let cache = [[], []];
  function token(id, t) {
    let x = vec(
      96,
      (i) => w["token.weight"][id * 96 + i] + w["position.weight"][t * 96 + i],
    );
    for (let l = 0; l < 2; l++) {
      const k = "layers." + l + ".",
        history = cache[l],
        q = linear(norm(x, k + "before"), k + "qkv");
      history.push(q);
      const y = new Float64Array(96);
      for (let h = 0; h < 96; h += 24) {
        const scores = history.map((r) => {
          let s = 0;
          for (let j = h; j < h + 24; j++) s += q[j] * r[j + 96];
          return s / Math.sqrt(24);
        });
        const max = Math.max(...scores),
          a = scores.map((s) => Math.exp(s - max)),
          sum = a.reduce((a, b) => a + b);
        for (let j = h; j < h + 24; j++)
          for (let i = 0; i < a.length; i++)
            y[j] += (a[i] / sum) * history[i][192 + j];
      }
      x = linear(y, k + "out").map((v, i) => v + x[i]);
      const z = linear(norm(x, k + "ff.0"), k + "ff.1").map(
        (v) => 0.5 * v * (1 + Math.tanh(0.79788456 * (v + 0.044715 * v ** 3))),
      );
      x = linear(z, k + "ff.3").map((v, i) => v + x[i]);
    }
    return x;
  }
  let x;
  for (let i = 0; i < ids.length; i++) x = token(ids[i], i);
  for (let n = 0; n < 110; n++) {
    const logits = linear(norm(x, "layers.2"), "layers.3"),
      id = logits.indexOf(Math.max(...logits));
    if (id === 256) break;
    result.push(id);
    ids.push(id);
    if (ids.length > 96) {
      ids.shift();
      cache = [[], []];
      for (let i = 0; i < 96; i++) x = token(ids[i], i);
    } else x = token(id, ids.length - 1);
  }
  return new TextDecoder().decode(Uint8Array.from(result));
}
onmessage = async (e) => {
  try {
    postMessage({ answer: decode(await load(), e.data) });
  } catch (err) {
    postMessage({ error: err.message });
  }
};
