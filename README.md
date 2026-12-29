# Switchboard

A support-intent router that knows when not to guess.

It reads one message, picks one of 150 support intents, and decides whether it is confident enough to file the message automatically or whether a person should look at it. The interesting part is not the classifier. It is the decision about when the classifier should keep its mouth shut, and the measurement that backs it up.

- Repository: https://github.com/ankushsingh21123-blip/switchboard
- Demo: https://switchboard-three-eta.vercel.app and https://ankushsingh21123-blip.github.io/switchboard/
- API: https://switchboard-three-eta.vercel.app/api/health, `/api/route`, `/api/batch`, `/api/model`, `/api/intents`, `/api/evaluation`
- Tests: 20, run with `npm test`
- Model: TF-IDF word unigrams and bigrams plus multinomial logistic regression, 150 classes, 12,000 features, trained with scikit-learn and exported as int8 weights for a dependency-free JavaScript implementation

## The problem

A support inbox is a sorting problem. Someone has to read each message and decide what it is about: a lost card, a balance question, a restaurant booking, a smart-home command. Sorting is easy to automate until the router is wrong, and then the wrong label is worse than no label, because the message silently goes to the wrong queue and nobody notices for a day.

So the router here answers two questions, not one: which intent, and is this confident enough to act on. Anything below the threshold is escalated with its top three guesses attached, so a person starts from a suggestion rather than from scratch.

## What the model is

- **Task**: single-label intent classification over the 150 intents of CLINC150, plus an out-of-scope decision.
- **Features**: TF-IDF over word unigrams and bigrams, `min_df=2`, `max_features=12000`, sublinear term frequency, L2 normalised.
- **Classifier**: multinomial logistic regression (`C=4.0`), scikit-learn 1.7.2.
- **Calibration**: temperature scaling, with the temperature fitted on the development split by minimising negative log-likelihood.
- **Threshold**: 0.59, the lowest threshold that reached 95% precision on auto-routed messages on the development split while keeping the most coverage.
- **Serving**: the trained weights are quantised to int8 and served by `core.js`, a plain JavaScript implementation of the same pipeline with no dependencies. It runs in Node for the API and in the browser for the demo, so the same code path produces the same answers in both places.

## Data

[CLINC150](https://github.com/clinc/oos-eval) (Larson et al., 2019), licensed CC BY 3.0. 150 intents across ten domains, 15,000 training messages, 3,000 development messages, 4,500 test messages, and 1,000 out-of-scope test messages that belong to none of the 150 intents. The out-of-scope rows are what make the abstention measurement possible: they are the messages a router should refuse to file.

No private data, no scraped personal information, no synthetic filler. The dataset is not vendored into this repository; `train.py` downloads nothing and reads `data/clinc150_full.json`, which you fetch once:

```bash
mkdir -p data
curl -L -o data/clinc150_full.json https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json
```

## Measured performance

All numbers below are produced by `train.py` on the CLINC150 test split, which is never used for training or for fitting the threshold. The threshold and the temperature are fitted on the development split only.

| Metric | Value |
| --- | --- |
| Test accuracy (150 intents) | **0.910** |
| Test macro F1 | **0.909** |
| Top-3 accuracy | **0.969** |
| Calibration error (ECE) before temperature scaling | 0.232 |
| Calibration error (ECE) after temperature scaling | **0.027** |
| Auto-route coverage on test | **0.919** |
| Precision of auto-routed in-scope messages on test | **0.951** |
| Precision across all messages, out-of-scope included | **0.883** |
| Out-of-scope messages escalated | **0.680** |
| Out-of-scope detection AUROC | **0.916** |

How to read that honestly:

- 91% accuracy over 150 fine-grained intents is a good result for a linear model, and it is not 99%. Roughly one message in eleven is labelled wrongly when the router is forced to choose.
- The threshold is what turns that into something safe to deploy: 91.9% of in-scope messages get filed automatically and 95.1% of those are correct. The remaining 8.1% go to a person.
- 68% of genuinely out-of-scope messages are caught and escalated. That means **32% of out-of-scope messages are still auto-routed** to a plausible-looking intent. This is the weakest number in the system, and it is the number that decides whether this is safe in a given product. Raising the threshold trades coverage for safety; the curve is in the training script.
- Calibration matters here because the threshold is a probability. Before temperature scaling the model was badly overconfident (ECE 0.232), so a 0.6 threshold did not mean 60% likely to be right. After scaling it does (ECE 0.027).
- The most common confusions are between intents that share vocabulary: `calendar` with `calendar_update`, `redeem_rewards` with `rewards_balance`, `replacement_card_duration` with `new_card`.
- Two real examples from the deployed model, both worth knowing before trusting it. `"my card was stolen and i need a new one"` scores 0.456 and is escalated with `replacement_card_duration` as its top guess: the abstention works. `"cancel my debit card"` scores 0.845 and is auto-routed to `cancel_reservation`: a wrong label with high confidence. Confidence is not the same as correctness, which is why the 95.1% precision number matters more than the coverage number.

## API

The API is a Node service in `server.js` using `node:http` with no dependencies. It runs locally with `npm start` and is deployed as a Vercel function through `api/[...path].js`, which hands every request to the same handler.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | service status and model dimensions |
| GET | `/api/model` | model card: task, training method, dataset, metrics, licences |
| GET | `/api/intents` | the 150 intent labels |
| GET | `/api/evaluation` | the measured metrics |
| POST | `/api/route` | `{ "text": "..." }` returns the intent, top 3, confidence and decision |
| POST | `/api/batch` | `{ "messages": ["...", ...] }` up to 200 messages, with a summary |
| POST | `/api/route/batch` | the same handler on a two-segment path; works with `npm start`, and returns 404 on the hosted deployment because Vercel's `api/[...path]` catch-all only matches one segment |

```bash
curl -s https://switchboard-three-eta.vercel.app/api/route \
  -H 'content-type: application/json' \
  -d '{"text":"I need to change the pin on my debit card"}'
```

```json
{
  "intent": "pin_change",
  "confidence": 0.9964,
  "top": [
    { "intent": "pin_change", "probability": 0.9964 },
    { "intent": "damaged_card", "probability": 0.0006 },
    { "intent": "rewards_balance", "probability": 0.0005 }
  ],
  "decision": "auto_route",
  "reason": "confidence 0.9964 is at or above the 0.59 threshold fitted on the development split for 95% routing precision",
  "threshold": 0.59
}
```

Errors are JSON with a stable shape (`{"error":{"code","message"}}`): 400 for an empty, oversized or non-JSON body, 404 for an unknown route, 405 for a method the route does not take, 413 for a body over 64 KB.

## Run it

```bash
npm start          # http://localhost:3000, no install step, no dependencies
npm test           # 20 tests, no install step
```

The demo lets you page through all 200 messages and filter by decision or incorrect auto-routes. You can retry a failed model or example download without reloading the page.

The tests cover rejection of non-object requests, validation of the entire batch before inference, tokenisation, the L2-normalised vector, the probability distribution, the threshold decision, an ambiguous message being escalated rather than mis-filed, a message with no learnable content being escalated, determinism, the exported model's internal consistency, the HTTP routes (including bad input, the batch alias and path traversal), and a parity test that replays 400 held-out messages through the JavaScript implementation and asserts it agrees with the scikit-learn model that produced them: 399 of 400 labels, 398 of 400 decisions, mean confidence difference 0.002, and the single disagreement is a near-tie at 0.502 against 0.495.

## Files

| File | What it is |
| --- | --- |
| `core.js` | tokeniser, TF-IDF vectoriser, int8 scorer and softmax; the whole inference path, shared by the API and the page |
| `server.js` | the HTTP API, the static file server and the model loader |
| `api/[...path].js` | the Vercel function entry point, which calls the same handler |
| `model.bin` | the served model: `"SWB1"`, `uint32 featureCount`, `uint32 classCount`, `float32 idf[]`, `int8 weights[]` (1,848,012 bytes) |
| `model.json` | vocabulary, per-class weight scale, biases, labels and the measured metrics |
| `index.html` | the demo page, with the model running in the visitor's browser |
| `samples.json` | 200 test rows the demo scores live |
| `golden.json` | 400 test rows with the Python model's own predictions, replayed by the parity test |
| `train.py` | training, evaluation and export |
| `test.mjs` | the test suite |
| `vercel.json` | static output and function settings |

## Retraining

`train.py` trains, evaluates and writes every artifact the site serves, so a clean clone can reproduce the deployment:

```bash
pip install -r requirements.txt      # scikit-learn 1.7.2, numpy 2.2.6
mkdir -p data
curl -L -o data/clinc150_full.json https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json
python3 train.py
```

It prints the full metric set and the chosen temperature and threshold, then writes `model.json`, `model.bin`, `golden.json` and `samples.json` into the repository root. `model.bin` is packed at the end of the script, from the same int8 weights and idf vector that `model.json` describes, so the file the page loads is always the file training produced. Running it on a clean clone today reproduces the committed `model.bin`, `model.json`, `golden.json` and `samples.json` byte for byte.

Nothing in the script is tuned against the test split: the temperature and the threshold come from the development split, and the test split is only ever scored.

## What this is not

- Not a general-purpose classifier. It knows the 150 CLINC150 intents and nothing else; a message from a different domain is out-of-scope by definition, and only 68% of those are caught.
- No domain-specific tuning, no active learning, no per-intent thresholds. A per-intent threshold would probably lift coverage at the same precision, and it is the obvious next step.
- No authentication on the API. It is a public demo with no stored data and no user accounts, so there is nothing to protect beyond the compute.
- The demo's 200-row slice is a small-sample estimate and will wobble around the full-test values above. Its precision reads lower than the 95.1% because the demo counts an out-of-scope message that got auto-routed as a wrong answer; 95.1% is the in-scope figure and 88.3% is the mixed figure across all 5,500 test messages.

## Attribution and licences

- Dataset: CLINC150, Larson et al. (2019), CC BY 3.0, from https://github.com/clinc/oos-eval.
- Training: scikit-learn (BSD-3-Clause) and NumPy (BSD-3-Clause). Used at training time only; the served inference code is original and has no dependencies.
- The classifier architecture (TF-IDF plus logistic regression) is standard. The implementation, the export format, the calibration and thresholding procedure, the API, the page and the tests were written for this project.
- **Authorship.** The code, the README and the deployment were written by Claude (Anthropic) working through Instinct, on Ankush Singh's brief and under his direction: he asked for a role-matched machine-learning project with an honest evaluation, and set the constraints (no paid services, no accounts of his changed, truthful attribution, no invented numbers). The dataset choice, the model, the abstention threshold, the metric set and the limits described above are documented here so they can be examined and defended on their merits.
- The measured numbers in this README are produced by `train.py` and by calls against the live API; none are estimated.

## Licence

MIT. See [LICENSE](LICENSE).
