# Evaluation methodology

## Unit of analysis

An evaluation is one model response to one prompt. Each reviewer assessment is a separate row. Reviewers assessing the same response share an evaluation_id and use distinct review_id values.

## Workflow

1. Import CSV or JSON Lines records.
2. Normalise aliases and validate required fields and rating ranges.
3. Record human ratings using the six-dimension rubric.
4. Calculate weighted scores and disclose rating coverage.
5. Generate lexical diagnostics for required terms and optional reference answers.
6. Compare model/version groups descriptively.
7. Examine heuristic flags and reviewer agreement.
8. Export evaluated records and summary reports.

## Lexical diagnostics

Required-term coverage reports the proportion of configured terms appearing in a response. Reference token-overlap F1 compares token counts between a response and a reference answer. Neither metric understands meaning, verifies facts, detects all harmful content or establishes semantic equivalence.

## Reviewer agreement

The tool pairs ratings from distinct reviewers for the same evaluation_id and dimension. It reports exact agreement and quadratic weighted Cohen's kappa. Kappa may be undefined when there are too few pairs or no variation. Agreement is not evidence of correctness.

## Model comparisons

Group summaries include review counts, unique responses, average and median weighted score, rating coverage and mean dimension ratings. Comparisons can be distorted by task mix, prompt difficulty, reviewer assignment, model version, incomplete ratings and small samples. The included dataset is synthetic and is not a benchmark.
