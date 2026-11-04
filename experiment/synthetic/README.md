# Known-truth synthetic evaluation

This experiment evaluates the paper's query-level validation claim when the
data-generating process and interventional ATE are known. It has four regimes:

- `identifiable`: four observed pre-treatment covariates, as declared for the
  telemetry case;
- `latent_confounder`: an unobserved common cause of PvP and retention;
- `orientation_ambiguous`: a weak but observed baseline confounder;
- `null`: no direct or mediated causal effect of PvP on retention.

`mediated_total_effect` is available as an optional stress-test regime. It is
not used by default because its post-treatment mediators do not match the
telemetry timing declared in the paper.

The output records every `(regime, replication, algorithm, alpha)` run. A
**safe pass** is a DoWhy DAG-backdoor pass with absolute error at most five
percentage points; an **unsafe pass** is a pass outside that tolerance. The
latent regime is intentionally not expected to be rejected perfectly: its
false-pass rate is part of the result. FCI is recorded as a PAG method, with
target and query-neighbourhood latent-confounding warnings reported separately.

For every accepted DAG run the output also records a placebo estimate,
subsample stability, and E-value. These are diagnostics rather than proofs of
identification; the summary explicitly reports the unsafe rate among runs that
pass all three diagnostics.

Run the full experiment:

```bash
python -m experiment.synthetic.run_known_truth --replications 100 --n 1280
```

Use `--regimes identifiable` for a quick pilot. Generated results are written
to `experiment/synthetic/results/` by default; the public package includes the
released 4,800-run CSV and summary used by the paper.
