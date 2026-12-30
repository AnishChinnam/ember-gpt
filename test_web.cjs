// Run the shipped browser decoder against the PyTorch fixture, without network I/O.
const { readFileSync } = require("node:fs");
const vm = require("node:vm"),
  assert = require("node:assert/strict");
const context = vm.createContext({
  window: {},
  TextEncoder,
  TextDecoder,
  fetch: async (path) => {
    const file = readFileSync("public/" + path);
    return {
      json: () => JSON.parse(file),
      arrayBuffer: () =>
        file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength),
    };
  },
});
for (const script of ["run.js", "worker.js"])
  vm.runInContext(readFileSync("public/" + script, "utf8"), context);
const run = context.window.run;
(async () => {
  const rows = [...run.training_examples, ...run.unseen];
  assert.equal(rows.length, 18);
  for (const [q, , reference] of rows) {
    let answer;
    context.postMessage = (result) => {
      answer = result.answer;
    };
    await context.onmessage({ data: q });
    assert.equal(answer, reference, q);
  }
  console.log("All 18 greedy outputs match the saved PyTorch run.");
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
