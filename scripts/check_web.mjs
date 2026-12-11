// Compare web/sentiment.js with Python predict_proba on every test text.
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { predict, prepare } from "../web/sentiment.js";

const model = prepare(JSON.parse(gunzipSync(readFileSync("web/model.json.gz"))));
const cases = JSON.parse(readFileSync("web/check.json", "utf8"));
let maxDiff = 0;
let sameLabel = 0;
for (const { text, probs } of cases) {
  const js = model.classes.map((c) => predict(model, text)[c]);
  maxDiff = Math.max(maxDiff, ...js.map((p, k) => Math.abs(p - probs[k])));
  const argmax = (a) => a.indexOf(Math.max(...a));
  if (argmax(js) === argmax(probs)) sameLabel++;
}
console.log(`cases=${cases.length} same_label=${sameLabel} max_prob_diff=${maxDiff.toExponential(2)}`);
if (sameLabel !== cases.length || maxDiff > 1e-4) process.exit(1);
