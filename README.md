# Switchboard

A support-intent router that knows when not to guess.

It reads one message, picks one of 150 support intents, and decides whether it is confident enough to file the message automatically or whether a person should look at it. The interesting part is not the classifier. It is the decision about when the classifier should keep its mouth shut, and the measurement that backs it up.

- Repository: https://github.com/ankushsingh21123-blip/switchboard
- Live demo: https://ankushsingh21123-blip.github.io/switchboard/ and https://switchboard-three-eta.vercel.app (both serve the same page; the model runs in your browser, so the page needs no inference server)
- Live API: https://switchboard-three-eta.vercel.app/api/health, `/api/route`, `/api/model`, `/api/intents`, `/api/evaluation`, `/api/batch`
- Tests: 15, run with `npm test`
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
- **Serving**: the trained weights are quantised to int8 (1.8 MB) and served by `src/core.js`, a plain JavaScript implementation of the same pipeline with no dependencies. It runs in Node for the API and in the browser for the demo.

## Data

[CLINC150](https://github.com/clinc/oos-eval) (Larson et al., 2019), licensed CC BY 3.0. 150 intents across ten domains, 15,000 training messages, 3,000 development messages, 4,500 test messages, and 1,000 out-of-scope test messages that belong to none of the 150 intents. The out-of-scope rows are what make the abstention measurement possible: they are the messages a router should refuse to file.

No private data, no scraped personal information, no synthetic filler. `train/train.py` downloads nothing: put `data_full.json` from the CLINC repository at `data/clinc150_full.json` and run the script.

## Measured performance

All numbers below are produced by `train/train.py` on the CLINC150 test split, which is never used for training or for fitting the threshold. The threshold and the temperature are fitted on the development split only.

| Metric | Value |
| --- | --- |
| Test accuracy (150 intents) | **0.910** |
| Test macro F1 | **0.909** |
| Top-3 accuracy | **0.969** |
| Calibration error (ECE) before temperature scaling | 0.232 |
| Calibration error (ECE) after temperature scaling | **0.027** |
| Auto-route coverage on test | **0.919** |
| Precision of auto-routed messages on test | **0.951** |
| Out-of-scope messages escalated | **0.680** |
| Out-of-scope detection AUROC | **0.916** |

How to read that honestly:

- 91% accuracy over 150 fine-grained intents is a good result for a linear model, and it is not 99%. Roughly one message in eleven is labelled wrongly when the router is forced to choose.
- The threshold is what turns that into something safe to deploy: 91.9% of messages get filed automatically and 95.1% of those are correct. The remaining 8.1% go to a person.
- 68% of genuinely out-of-scope messages are caught and escalated. That means **32% of out-of-scope messages are still auto-routed** to a plausible-looking intent. This is the weakest number in the system, and it is the number that decides whether this is safe in a given product. Raising the threshold trades coverage for safety; the curve is in the training script.
- Calibration matters here because the threshold is a probability. Before temperature scaling the model was badly overconfident (ECE 0.232), so a 0.6 threshold did not mean 60% likely to be right. After scaling it does (ECE 0.027).
- The most common confusions are between intents that share vocabulary: `calendar` with `calendar_update`, `redeem_rewards` with `rewards_balance`, `replacement_card_duration` with `new_card`.
- Two real examples from the deployed model, both worth knowing before trusting it. `"my card was stolen and i need a new one"` scores 0.456 and is escalated with `replacement_card_duration` as its top guess: the abstention works. `"cancel my debit card"` scores 0.845 and is auto-routed to `cancel_reservation`: a wrong label with high confidence. Confidence is not the same as correctness, which is why the 95.1% precision number matters more than the coverage number.

## API

The API is a Node service in `src/server.js` using `node:http` with no dependencies.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | service status and model dimensions |
| GET | `/api/model` | model card: task, training method, dataset, metrics, licences |
| GET | `/api/intents` | the 150 intent labels |
| GET | `/api/evaluation` | the measured metrics |
| POST | `/api/route` | `{ "text": "..." }` returns the intent, top 3, confidence and decision |
| POST | `/api/batch` | `{ "messages": ["...", ...] }` up to 200 messages, with a summary |
| POST | `/api/route/batch` | the same handler on a two-segment path; works on the local server, and returns 404 on the hosted deployment because Vercel's `api/[...path]` catch-all only matches one segment |

```bash
curl -s localhost:3000/api/route -H 'content-type: application/json' \
  -d '{"text":"I need to change the pin on my debit card"}'
```

```json
{
  "intent": "pin_change",
  "confidence": 1,
  "top": [{ "intent": "pin_change", "probability": 1 }, ...],
  "decision": "auto_route",
  "reason": "confidence 1 is at or above the 0.59 threshold fitted on the development split for 95% routing precision",
  "threshold": 0.59
}
```

Errors are JSON with a stable shape (`{"error":{"code","message"}}`): 400 for an empty, oversized or non-JSON body, 404 for an unknown route, 405 for a method the route does not take, 413 for a body over 64 KB.

## Run it

```bash
npm start          # http://localhost:3000, no install step, no dependencies
npm test           # 15 tests, no install step
```

Tests cover tokenisation, the L2-normalised vector, the probability distribution, the threshold decision, a message with no learnable content being escalated, determinism, the exported model's internal consistency, the HTTP routes (including bad input and path traversal), and a parity test that replays 400 held-out messages through the JavaScript implementation and asserts it agrees with the scikit-learn model that produced them (currently 399 of 400 labels, 398 of 400 decisions, mean confidence difference 0.002 - the single disagreement is a near-tie at 0.502 against 0.495).

## Retraining

```bash
cd train
pip install -r requirements.txt
# put data_full.json from https://github.com/clinc/oos-eval at ../data/clinc150_full.json
python3 train.py            # writes ../model/model.json, weights.bin, idf.bin
python3 dump_golden.py      # regenerates the parity fixture the JavaScript tests replay
```

The script prints the full metric set and the chosen temperature and threshold. Nothing in it is tuned against the test split.

## What this is not

- **No inference server is hosted.** The public demo is a static page on GitHub Pages, and the model runs in the visitor's browser: it downloads the same 1.8 MB of int8 weights and scores the message locally, typically in well under 100 ms. The Node API in this repository is the same model behind HTTP and runs anywhere Node 20 runs; it is tested, not deployed, because the free hosts available to me all needed a paid plan, a card, or a new account sign-in that was not mine to make. Say so plainly rather than implying a live API.
- Not a general-purpose classifier. It knows the 150 CLINC150 intents and nothing else; a message from a different domain is out-of-scope by definition, and only 68% of those are caught.
- No domain-specific tuning, no active learning, no per-intent thresholds. A per-intent threshold would probably lift coverage at the same precision, and it is the obvious next step.
- The demo slice shipped in `samples.json` is 200 rows drawn from the test split (160 in-scope, 40 out-of-scope) so that a visitor can watch the numbers being recomputed live. Its precision reads lower than the 95.1% above because the demo counts an out-of-scope message that got auto-routed as a wrong answer; 95.1% is the in-scope figure, and the mixed figure, measured the same way across all 5,500 test messages, is 88.3%. The slice is a 200-row estimate on top of that.

## Attribution and licences

- Dataset: CLINC150, Larson et al. (2019), CC BY 3.0, from https://github.com/clinc/oos-eval.
- Training: scikit-learn (BSD-3-Clause) and NumPy (BSD-3-Clause). Used at training time only; the served inference code is my own and has no dependencies.
- The classifier architecture (TF-IDF plus logistic regression) is standard; the implementation, the export format, the calibration and thresholding procedure, the API and the tests were written for this project.
- Built by Ankush Singh with AI assistance (Claude, working through Instinct). The design decisions, the metric choices and the threshold policy are mine to explain.

## Licence

MIT. See [LICENSE](LICENSE).
