// Re-implementation of the scikit-learn pipeline (TfidfVectorizer char_wb + word, logistic regression)
// for the browser. scripts/check_web.mjs verifies it against Python on the whole test split.

const WORD = /[\p{L}\p{N}_]+/gu; // Python (?u)\w; tokens shorter than 2 are dropped below
const SPACE = /[^\S\uFEFF]+/g; // JS \s also matches U+FEFF, Python whitespace does not

export function prepare(raw) {
  for (const key of ["char_wb", "word"]) {
    const part = raw[key];
    part.index = new Map(part.terms.map((t, i) => [t, i]));
  }
  return raw;
}

const URL = /(?:https?:\/\/|www\.)[\S﻿]+/gu; // Python \S includes U+FEFF
const MENTION = /@[\p{L}\p{N}_]+/gu; // Python @\w+

export function normalize(text) {
  const t = text.toLowerCase().replace(URL, " ").replace(MENTION, " ");
  return t.replace(SPACE, " ").replace(/^ | $/g, "");
}

function charWbNgrams(text, [minN, maxN]) {
  const out = [];
  for (const word of text.split(SPACE).filter(Boolean)) {
    const w = Array.from(` ${word} `); // code points, like Python str
    for (let n = minN; n <= maxN; n++) {
      let offset = 0;
      out.push(w.slice(offset, offset + n).join(""));
      while (offset + n < w.length) {
        offset++;
        out.push(w.slice(offset, offset + n).join(""));
      }
      if (offset === 0) break; // short word counted once, as in scikit-learn
    }
  }
  return out;
}

function wordNgrams(text, [minN, maxN]) {
  const tokens = (text.match(WORD) || []).filter((t) => Array.from(t).length >= 2);
  const out = [];
  for (let n = minN; n <= maxN; n++) {
    for (let i = 0; i + n <= tokens.length; i++) out.push(tokens.slice(i, i + n).join(" "));
  }
  return out;
}

function addScores(part, grams, scores) {
  const counts = new Map();
  for (const g of grams) {
    const i = part.index.get(g);
    if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
  }
  const values = [];
  let norm = 0;
  for (const [i, c] of counts) {
    const v = (1 + Math.log(c)) * part.idf[i]; // sublinear_tf
    values.push([i, v]);
    norm += v * v;
  }
  norm = Math.sqrt(norm) || 1; // l2 norm per vectorizer
  for (const [i, v] of values) {
    for (let k = 0; k < scores.length; k++) scores[k] += (v / norm) * part.coef[k][i];
  }
}

export function predict(model, text) {
  const t = normalize(text);
  const scores = [...model.intercept];
  addScores(model.char_wb, charWbNgrams(t, model.char_wb.ngram_range), scores);
  addScores(model.word, wordNgrams(t, model.word.ngram_range), scores);
  const max = Math.max(...scores);
  const exp = scores.map((s) => Math.exp(s - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  return Object.fromEntries(model.classes.map((c, k) => [c, exp[k] / sum]));
}
