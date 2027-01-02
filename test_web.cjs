// Run the shipped browser decoder against the PyTorch fixture, without network I/O.
const { readFileSync } = require("node:fs");
const vm = require("node:vm"),
  assert = require("node:assert/strict");
let offline = false;
const worker = () => {
  const context = vm.createContext({
    window: {},
    TextEncoder,
    TextDecoder,
    fetch: async (path) => {
      if (offline) return { ok: false, status: 503 };
      const file = readFileSync("public/" + path);
      return {
        ok: true,
        json: () => JSON.parse(file),
        arrayBuffer: () =>
          file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength),
      };
    },
  });
  for (const script of ["run.js", "worker.js"])
    vm.runInContext(readFileSync("public/" + script, "utf8"), context);
  return context;
};
let context = worker();
const run = context.window.run;
async function ask(question) {
  let reply;
  context.postMessage = (result) => {
    reply = result;
  };
  await context.onmessage({ data: question });
  return reply;
}
(async () => {
  const rows = [...run.training_examples, ...run.unseen];
  assert.equal(rows.length, 18);
  for (const [q, , reference] of rows)
    assert.equal((await ask(q)).answer, reference, q);
  console.log("All 18 greedy outputs match the saved PyTorch run.");

  // Same limits as infer.respond: 1 to 80 UTF-8 bytes after trimming.
  assert.match((await ask("   ")).error, /1 to 80/);
  assert.match((await ask("é".repeat(41))).error, /1 to 80/);
  assert.ok((await ask("é".repeat(40))).answer !== undefined);

  // A failed download is reported once, then retried on the next question.
  offline = true;
  context = worker();
  assert.match((await ask("Who is Alice?")).error, /model weights/);
  offline = false;
  assert.equal((await ask("Who is Alice?")).answer, "A curious girl.");
  console.log("Input limits and weight download retry behave as expected.");
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
