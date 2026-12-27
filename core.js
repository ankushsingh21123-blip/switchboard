// Core inference for Switchboard. Pure JavaScript with no dependencies, so the
// same code runs in Node (the API) and in the browser (the demo page).
//
// The pipeline mirrors the scikit-learn vectoriser the model was trained with:
//   strip accents -> lowercase -> word tokens -> unigrams + bigrams
//   -> sublinear tf (1 + log count) -> multiply by idf -> L2 normalise
//   -> linear scores (int8 weights * per-class scale + bias) -> temperature
//   -> softmax
// tests/parity checks this against the Python model's own predictions.

const ACCENT = /[\u0300-\u036f]/g;
const WORD = /[\p{L}\p{N}_]+/gu;

export function normalise(text) {
  return String(text).normalize('NFD').replace(ACCENT, '').toLowerCase();
}

export function tokenize(text) {
  const t = normalise(text);
  const words = t.match(WORD);
  return words === null ? [] : words;
}

export function termCounts(text) {
  const words = tokenize(text);
  const counts = new Map();
  const bump = (term) => counts.set(term, (counts.get(term) || 0) + 1);
  for (let i = 0; i < words.length; i += 1) {
    bump(words[i]);
    if (i + 1 < words.length) bump(`${words[i]} ${words[i + 1]}`);
  }
  return counts;
}

// model.bin layout: "SWB1" + uint32 featureCount + uint32 classCount + float32 idf[]
// + int8 weights[] (class-major: classCount rows of featureCount values).
export function unpackModel(meta, packed) {
  const bytes = packed instanceof Uint8Array ? packed : new Uint8Array(packed);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== 'SWB1') throw new Error(`model.bin magic is ${JSON.stringify(magic)}, expected SWB1`);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const features = view.getUint32(4, true);
  const classes = view.getUint32(8, true);
  const idfStart = 12;
  const idf = new Float32Array(bytes.buffer.slice(bytes.byteOffset + idfStart, bytes.byteOffset + idfStart + features * 4));
  const weights = new Int8Array(
    bytes.buffer.slice(bytes.byteOffset + idfStart + features * 4, bytes.byteOffset + idfStart + features * 4 + features * classes),
  );
  return new Router(meta, weights, idf);
}

export class Router {
  constructor(model, weights, idf) {
    this.labels = model.labels;
    // vocab is an array of terms indexed by feature id, as exported from the vectoriser
    this.vocab = new Map(model.vocab.map((term, i) => [term, i]));
    this.scale = Float32Array.from(model.scale);
    this.bias = Float32Array.from(model.bias);
    this.metrics = model.metrics;
    this.temperature = model.metrics.temperature;
    this.threshold = model.metrics.threshold;
    this.weights = weights; // Int8Array, labels.length * vocabSize
    this.idf = idf; // Float32Array, vocabSize
    this.featureCount = idf.length;
    if (weights.length !== this.labels.length * this.idf.length) {
      throw new Error(
        `weight matrix is ${weights.length} values but ${this.labels.length} labels x ` +
          `${this.idf.length} features needs ${this.labels.length * this.idf.length}`,
      );
    }
  }

  // Sparse tf-idf vector as [index, value] pairs, L2 normalised like sklearn.
  vectorize(text) {
    const counts = termCounts(text);
    const idx = [];
    const val = [];
    for (const [term, count] of counts) {
      const i = this.vocab.get(term);
      if (i === undefined) continue;
      const tf = 1 + Math.log(count);
      idx.push(i);
      val.push(tf * this.idf[i]);
    }
    let norm = 0;
    for (const v of val) norm += v * v;
    norm = Math.sqrt(norm);
    if (norm > 0) for (let j = 0; j < val.length; j += 1) val[j] /= norm;
    return { idx, val };
  }

  scores(text) {
    const { idx, val } = this.vectorize(text);
    const n = this.labels.length;
    const out = new Float64Array(n);
    for (let c = 0; c < n; c += 1) {
      const base = c * this.idf.length;
      const s = this.scale[c];
      let acc = this.bias[c];
      for (let j = 0; j < idx.length; j += 1) acc += this.weights[base + idx[j]] * s * val[j];
      out[c] = acc;
    }
    return out;
  }

  probabilities(text) {
    const s = this.scores(text);
    let max = -Infinity;
    for (const v of s) if (v > max) max = v;
    const exps = new Float64Array(s.length);
    let sum = 0;
    for (let i = 0; i < s.length; i += 1) {
      const e = Math.exp((s[i] - max) / this.temperature);
      exps[i] = e;
      sum += e;
    }
    for (let i = 0; i < s.length; i += 1) exps[i] /= sum;
    return exps;
  }

  predict(text, { k = 3 } = {}) {
    const p = this.probabilities(text);
    const order = Array.from(p.keys()).sort((a, b) => p[b] - p[a]);
    const top = order.slice(0, k).map((i) => ({ intent: this.labels[i], probability: round(p[i]) }));
    const confidence = p[order[0]];
    const decision = this.decide(confidence);
    return {
      intent: this.labels[order[0]],
      confidence: round(confidence),
      top,
      decision: decision.decision,
      reason: decision.reason,
      threshold: this.threshold,
    };
  }

  decide(confidence) {
    if (confidence >= this.threshold) {
      return {
        decision: 'auto_route',
        reason:
          `confidence ${round(confidence)} is at or above the ${this.threshold} threshold ` +
          'fitted on the development split for 95% routing precision',
      };
    }
    return {
      decision: 'escalate',
      reason:
        `confidence ${round(confidence)} is below the ${this.threshold} threshold, so this ` +
        'message goes to a person instead of being filed automatically',
    };
  }
}

export function round(x, dp = 4) {
  const f = 10 ** dp;
  return Math.round(x * f) / f;
}
