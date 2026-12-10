/* Verifies the browser (app.js) MLP math reproduces scikit-learn exactly.
   Run after training:  node train/parity_check.js
   Compares model.json forward pass vs train.py's saved sklearn probabilities
   (data/test_check.json, first 200 test rows). Max abs diff must be < 1e-3
   (weights are rounded to 5 decimals on export). */
const fs = require("fs");
const path = require("path");
const root = path.join(__dirname, "..");
const model = JSON.parse(fs.readFileSync(path.join(root, "model.json"), "utf8"));
const check = JSON.parse(fs.readFileSync(path.join(root, "data", "test_check.json"), "utf8"));

function predict(x) {
  let a = x;
  for (const layer of model.layers) {
    const W = layer.weights, b = layer.bias;
    const y = new Array(b.length).fill(0);
    for (let j = 0; j < W.length; j++) {
      const aj = a[j]; if (!aj) continue;
      for (let k = 0; k < b.length; k++) y[k] += aj * W[j][k];
    }
    for (let k = 0; k < b.length; k++) y[k] += b[k];
    if (layer.activation === "relu") { a = y.map((v) => Math.max(0, v)); }
    else {
      const mx = Math.max(...y); let s = 0;
      a = y.map((v) => { const e = Math.exp(v - mx); s += e; return e; });
      a = a.map((v) => v / s);
    }
  }
  return a;
}

let maxDiff = 0, argmaxMatch = 0;
check.X.forEach((x, i) => {
  const p = predict(x), ref = check.probs[i];
  const am = (arr) => arr.indexOf(Math.max(...arr));
  if (am(p) === am(ref)) argmaxMatch++;
  for (let k = 0; k < p.length; k++) maxDiff = Math.max(maxDiff, Math.abs(p[k] - ref[k]));
});
console.log(`rows=${check.X.length} argmax_match=${argmaxMatch}/${check.X.length} max_prob_diff=${maxDiff.toExponential(2)}`);
console.log(maxDiff < 1e-3 && argmaxMatch === check.X.length ? "PARITY OK ✅" : "PARITY FAIL ❌");
process.exit(maxDiff < 1e-3 && argmaxMatch === check.X.length ? 0 : 1);
