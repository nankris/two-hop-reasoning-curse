# Two-hop sweep results

All requested runs are complete.

Runs used the supplied code/twohop.py unchanged, CPU, full batch, 2 OpenMP threads per run, up to four concurrent processes, a local Python environment. Grid A uses learning rate 0.001, weight decay 0.1 and evaluation every 100 steps; Grid B uses fraction 1.0 and evaluation every 10 steps through 300, then every 100 steps. All runs use 2,500 steps and seeds 0–2. Accuracy is strict top-1. Brackets give seed minimum and maximum. A peak is the earliest evaluated step tied for a seed’s maximum; peak steps are summarized across seeds. N/A means no completed runs are available or the subgroup contains no examples.

The model has four layers, width 128 and four attention heads; the synthetic task has 200 subjects.

## Known discrepancy

Dense investigation, fraction 1.0 (seeds 0, 1, 2):

Seed | Step 100 | Peak through step 300 | First peak step | Step 300
--- | ---: | ---: | ---: | ---:
0 | 0.00% | 0.00% | 10 | 0.00%
1 | 0.50% | 0.50% | 40 | 0.50%
2 | 0.00% | 0.50% | 110 | 0.50%

Identity examples contain one bridge-token ID, predict that same token at position 0, and padding appears only after it; changing those later positions left the logits unchanged in a direct causal-mask check. Composed queries are read at their final position. The implementation uses integer IDs, not text tokenization. Its four TransformerEncoder layers begin as identical clones, and the input embeddings and output head are separate. The source description does not specify enough to isolate the cause; no indexing or masking bug was established.

## Grid A

Fraction | Seeds completed | Subgroup | Step 100 | Peak | Peak step | Final
--- | ---: | --- | ---: | ---: | ---: | ---:
0 | 3 | with identity | N/A | N/A | N/A | N/A
0 | 3 | without identity | 0.67% [0.00%, 1.00%] | 1.00% [0.50%, 1.50%] | 400 [100, 900] | 0.17% [0.00%, 0.50%]
0.25 | 3 | with identity | 1.33% [0.00%, 4.00%] | 1.33% [0.00%, 4.00%] | 100 [100, 100] | 0.00% [0.00%, 0.00%]
0.25 | 3 | without identity | 0.44% [0.00%, 0.67%] | 1.11% [0.67%, 1.33%] | 667 [500, 800] | 0.44% [0.00%, 0.67%]
0.5 | 3 | with identity | 1.33% [0.00%, 2.00%] | 1.67% [1.00%, 2.00%] | 700 [100, 1900] | 0.67% [0.00%, 1.00%]
0.5 | 3 | without identity | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 100 [100, 100] | 0.00% [0.00%, 0.00%]
1.0 | 3 | with identity | 0.17% [0.00%, 0.50%] | 0.33% [0.00%, 0.50%] | 133 [100, 200] | 0.17% [0.00%, 0.50%]
1.0 | 3 | without identity | N/A | N/A | N/A | N/A

## Grid B

Weight decay | Learning rate | Seeds completed | Step 100 | Peak | Peak step | Final
---: | ---: | ---: | ---: | ---: | ---: | ---:
0 | 3e-4 | 3 | 0.17% [0.00%, 0.50%] | 0.17% [0.00%, 0.50%] | 10 [10, 10] | 0.00% [0.00%, 0.00%]
0 | 1e-3 | 3 | 0.17% [0.00%, 0.50%] | 0.33% [0.00%, 0.50%] | 53 [10, 110] | 0.17% [0.00%, 0.50%]
0 | 3e-3 | 3 | 1.00% [0.50%, 2.00%] | 1.17% [0.50%, 2.00%] | 33 [10, 70] | 1.00% [0.50%, 2.00%]
0.1 | 3e-4 | 3 | 0.17% [0.00%, 0.50%] | 0.17% [0.00%, 0.50%] | 10 [10, 10] | 0.17% [0.00%, 0.50%]
0.1 | 1e-3 | 3 | 0.17% [0.00%, 0.50%] | 0.33% [0.00%, 0.50%] | 53 [10, 110] | 0.17% [0.00%, 0.50%]
0.1 | 3e-3 | 3 | 0.83% [0.50%, 1.50%] | 35.67% [4.00%, 53.50%] | 2367 [2300, 2500] | 35.50% [4.00%, 53.50%]
1.0 | 3e-4 | 3 | 0.17% [0.00%, 0.50%] | 0.33% [0.00%, 0.50%] | 140 [10, 400] | 0.17% [0.00%, 0.50%]
1.0 | 1e-3 | 3 | 0.33% [0.00%, 0.50%] | 0.67% [0.00%, 1.50%] | 833 [10, 2400] | 0.50% [0.00%, 1.50%]
1.0 | 3e-3 | 3 | 0.33% [0.00%, 1.00%] | 7.33% [3.00%, 11.50%] | 733 [400, 1400] | 0.67% [0.00%, 2.00%]

## Comparison with the reported results

Overall: No. The early identity-bridge claim does not reproduce in the completed runs:

- Fraction 0.25, step 100: reported 25%; this run 1.33% [0.00%, 4.00%].
- Fraction 0.5, step 100: reported 38%; this run 1.33% [0.00%, 2.00%].
- Fraction 1.0, step 100: reported 35%; this run 0.17% [0.00%, 0.50%].
- Fraction 0.25, step 2500: reported about 7%; this run 0.00% [0.00%, 0.00%].
- Fraction 0.5, step 2500: reported about 14%; this run 0.67% [0.00%, 1.00%].
- Fraction 1.0, step 2500: reported about 15%; this run 0.17% [0.00%, 0.50%].
- No identity examples, final: reported 0 of 600; this run 0.17% [0.00%, 0.50%].
- Fraction 0, without-identity subgroup: reported exactly 0; step 100 0.67% [0.00%, 1.00%], final 0.17% [0.00%, 0.50%].
- Fraction 0.25, without-identity subgroup: reported exactly 0; step 100 0.44% [0.00%, 0.67%], final 0.44% [0.00%, 0.67%].
- Fraction 0.5, without-identity subgroup: reported exactly 0; step 100 0.00% [0.00%, 0.00%], final 0.00% [0.00%, 0.00%].

All requested sweep settings are complete.

The source reports do not specify every architectural, tokenization, data and initialization detail, so the reason for the mismatch and whether the reported fading mechanism applies here remain unexplained. The comparison is limited by these implementation differences.
