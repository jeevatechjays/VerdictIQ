# Evals

Status: Week 1 placeholder. The full eval plan is Week 3.

## Current golden set

15 synthetic, seeded cases in `data/cases/freight/case_01` .. `case_15`. Vendors are fictional.

| Cases | Scenario | Expected verdict |
|---|---|---|
| 01–03 | Clean invoices | `PASS` |
| 04–05 | Rate above contract | `MISMATCH` |
| 06 | Rate +0.5% (rounding, inside 1% tolerance) | `PASS` |
| 07 | Quantity x rate wrong | `MISMATCH` |
| 08 | Total wrong | `MISMATCH` |
| 09 | Duplicate invoice number | `MISMATCH` |
| 10 | Invoice date outside contract term | `MISMATCH` |
| 11 | No contract for vendor | `CANNOT_CHECK` |
| 12 | Amendment explains higher rate | `PASS_EXPLAINED` |
| 13 | Stale amendment A1 vs newer A2 (precedence) | `PASS_EXPLAINED` |
| 14 | Overcharge cancelled by a credit note | `PASS_EXPLAINED` |
| 15 | Two amendments, same effective date, different rates | `NEEDS_REVIEW` |

## Run

```bash
verdictiq eval --pack freight_ratecard            # real LLM via SubAPI
verdictiq eval --pack freight_ratecard --llm mock # deterministic, no SubAPI
```

Mock runs prove the pipeline. Only SubAPI runs measure the agent's own choices.

## Metrics printed

- **Verdict accuracy** — share of cases where the verdict equals the expected verdict.
- **False-alarm rate** — innocent cases (expected `PASS` or `PASS_EXPLAINED`) that were flagged `MISMATCH`.
- **Missed-mismatch rate** — expected `MISMATCH` cases that were not flagged `MISMATCH`.
- **Average latency** per case.
- **Average tokens** per case (and estimated API-equivalent cost).

Reports are written to `evals/reports/`.

## Week 3 plan

- Grow to 50+ cases, with a dev / held-out split.
- LLM-as-judge for explanation quality, checked for agreement with hand labels.
- Trajectory checks: did the agent take sensible actions in a sensible order, within the step cap.
- Weakened-agent check: disable `investigate`. False alarms must rise. If they do not, the set does not test the agent.
- Prompt-injection cases (instructions hidden in invoice notes).

---

# Week 2 additions

## Suites

51 cases in 3 suites: golden 15, qa 25, harness 11. The harness suite is `data/cases/freight_harness/` (h01 to h11). Expected keys were written before running. Harness cases add optional `expected_action` (`payment_hold` or null) and `expected_recommendation_kind`.

```bash
verdictiq eval --suite harness --llm mock        # 11 harness cases
verdictiq eval --suite harness                   # real model
verdictiq eval --with-actions                    # also check hold proposals
verdictiq eval                                   # all 51 cases
```

`eval` runs with `--no-action` by default, so latency never includes waiting for a human. `--with-actions` asserts "a hold is proposed if and only if the key expects one". It never approves.

## Failure categories

`evals/categorize.py` labels each failed or degraded run from its trace. A run can have more than one label.

| Category | Meaning | Trace signal |
|---|---|---|
| `wrong_tool` | The model asked for a tool that does not exist. | `tool_error` with `unknown_tool` |
| `bad_arguments` | Tool args failed the schema or semantic checks. | `tool_error` with `invalid_args` |
| `gave_up_early` | The model stopped while a tool still held the explanation. The fallback found it. | `fallback_completion`, then a tool result `[explained]` |
| `looped` | The same tool and args were repeated. | `loop_detected` |
| `hallucinated` | The explanation was ungrounded or contradicted the verdict, so the template was used. | `fallback_template` with "ungrounded" or "contradicted" |
| `budget_stop` | A run cap was hit. | `budget_stop` |
| `infra` | A timeout, 5xx or dropped connection. | `retry`, or an error with "timed out" or "HTTP 5" |

Note: the mock q11 `hallucinated` count is the known guard strictness for NEEDS_REVIEW, not a real hallucination (see DECISIONS.md, "Monday's findings").

## New metrics

- **`action_accuracy`**: share of cases where the hold proposal matches `expected_action` (proposal if and only if expected).
- **`recommendation_accuracy`**: share of cases where the recommendation kind matches `expected_recommendation_kind`.
- **Cost**: average and p95 cost per case, API-equivalent, from the trace.
- **Latency**: average and p95 per case.
- **Tool errors and retries**: counts per run from the trace.
- **Failure-category table**: counts per category.

## Week 2 results

Real model, 51 cases, 2026-12-11.

| Metric | Value |
|---|---|
| Verdict accuracy | 51/51 (100%) verdicts; failed-rules, overcharge and recommendation accuracy 100%; false alarms 0%; missed mismatches 0% |
| Avg / p95 cost per case | $0.0221 / $0.0444 |
| Avg / p95 latency per case | 22.1 s / 44.4 s |

Also: 137 LLM calls in total, about 6.1k tokens per invoice on average, and a total cost of about $1.13.

Gate: 100% verdict accuracy and 0% false alarms on all 51 cases.

### Failure categories in the real run

hallucinated = 5 (case_01, case_05, q05, q22, h11)

- These are cases where the explanation guard rejected the LLM's wording and the template explanation was used.
- Every verdict was still correct.
- The guard is deliberately strict. Loosening it safely is a Week 3 item.
- The mock run now has no failure categories.
