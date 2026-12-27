# Credit card fraud detection

[Türkçe](README.md)

Rank 30 synthetic transactions, adjust the alert threshold and inspect each score contribution. The demo runs offline without an account or real card data.

![Alert threshold for synthetic transactions](screenshot.png)

## Your call

Decide whether to review the 20:07 transaction for TRY 8,640 before seeing its score. Scroll through four clues. A familiar device would lower the score from 98 to 73 and reduce the alert count from seven to six. Only the review decision carries over to the original transaction. The example never changes the dataset.

Compare your first call with your final decision and optionally identify the most influential clue. Skipping the first decision skips the comparison. Only the final decision goes to the desk. Restarting the story leaves desk decisions in place. Reloading the page clears all decisions.

Use **Open desk** to skip the story or **Story** to return. At a threshold of 99, the 98-point case stays hidden and its decision is preserved.

Under **Score and model**, set the review capacity to three. A threshold of 92 includes four transactions because of a tie. With only three slots, the earlier transaction wins the tie.

## Run

Tested with Python 3.14. Install NumPy once before running offline.

```sh
python -m venv .venv
```

Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux

```sh
source .venv/bin/activate
```

```sh
python -m pip install numpy==2.5.5
python demo.py
```

Open [127.0.0.1:8771](http://127.0.0.1:8771/) and select **EN**. Stop the server with Ctrl+C. To open the app directly in a browser, export a single HTML file.

```sh
python demo.py --export .qa/Kart.html
```

## Review

1. Drag the line in **Threshold** or focus it and use the arrow keys. Scores at or above the threshold enter the queue. A threshold of 75 yields 7 alerts, while 92 yields 4.
2. Pick an active point and select **Review**. Clear, flag or skip the transaction on the receipt.
3. Edit decisions in **List**. Decisions stay with their transactions across threshold changes and reset on reload. Only theme and language preferences persist.
4. Once the review is complete, **Reset this queue** clears decisions at or above the current threshold. Decisions below it are preserved.

## Scoring

| Factor | Points |
| --- | --- |
| Amount | 1 per full TRY 300, capped at 30 |
| New device | 25 |
| Each attempt after the first | 6, up to 30 in this sample |
| New merchant | 15 |

A TRY 8,640 purchase on a new device at a new merchant with six attempts scores 98 (28 + 25 + 30 + 15). This rule score has no probabilistic interpretation and uses no trained model.

[demo.py](demo.py) computes scores and calls [ranking.py](ranking.py). The experiment's `rank_at_k` uses the same stable ordering. Earlier transactions win ties under a fixed review budget. The threshold view includes every tie at the cutoff.

## Evaluation limits

[Historical experiments](docs/STACKING.md) inspected the final time window repeatedly. Treat those results as exploratory. [fraud_experiment.py](fraud_experiment.py) reproduces that historical analysis. The demo never runs it or loads historical data.

[holdout.py](holdout.py) provides a separate evaluation path. `train(development, observed_until=..., budget=...)` fits logistic regression on development data alone. Include every previously inspected period in the observation cutoff. `evaluate_once(future)` accepts only later transactions. It reserves the time window in a local SQLite ledger before prediction, even if scoring subsequently fails. Use the same ledger across models sharing a timeline. Replacing or deleting it defeats the overlap check.

Raw data redistribution rights remain unverified. The demo includes only synthetic examples defined in code. No new independent performance estimate is reported.

## Tests

```sh
python -m pip install -r requirements-dev.txt -r requirements-optimization.txt
python -m pytest -q
```

[Synthetic tests](tests/test_demo.py) cover exported data, ties, the observation cutoff and overlapping evaluation windows.

The optional [browser test](tests/review.cjs) uses Node.js and Playwright with Edge on Windows or Playwright Chromium elsewhere. It verifies decision transfer, filtering and queue reset in the exported file at 360 and 1280 pixels.

```sh
npm install --no-save --package-lock=false playwright
# Outside Windows: npx playwright install chromium
python demo.py --export .qa/Kart.html
node tests/review.cjs
```

## License

Code and documentation are available under the [MIT License](LICENSE). Third-party components retain their own licenses. The NAKI avatar and brand marks are excluded from this license.
