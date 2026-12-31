# Skills audit, 31 December 2026

Four skill libraries were applied to this tree: `research-skills-full` (test-driven development, verify-evidence,
and the reproducibility material), `coding-skills` (the torch-geometric review and the Lightning guidance),
`research-loop-skills` and `research-intelligence-skills`. The pass was a reading of the code and tests against those
standards, not a rewrite: nothing here restructures the repository.

Findings, ranked by whether they threaten a claim the repository makes.

## 1. The provenance test does not test the provenance claim

`README.md` and `docs/PROVENANCE.md` claim that no line of the authors' code is in this repository.
`tests/test_no_borrowed_code.py` enforces three things: no `vendor` directory, no import edge out of `model/` to
anything but the standard library, torch, numpy and this repository, and no reference to the authors' repository in
`model/` or the README. None of those catches copied code. Code pasted into `model/` with the names changed passes
all three, and that is exactly the failure the claim is about.

This is not fixable inside the repository: the check needs the upstream tree, which is deliberately not shipped. The
honest options are (a) weaken the sentence to what the test proves, or (b) add a check that takes the upstream
repository's path as an argument and refuses to pass without it, run in CI or by hand. Both are decisions for the
author, so nothing was changed.

## 2. A test that reproduces a bug cannot be watched failing

`tests/test_report_matches_run.py` was written after the defect it names (the report rebuilding the model instead of
scoring saved predictions) and the defect is now fixed, so nobody can re-watch the test fail. The test still names
the break it catches and would catch a regression; the gap is procedural, not structural, and is recorded here
rather than papered over.

The same applies to `tests/test_rename_preserves_structure.py`, added today: it was watched failing three times
while the rename was being applied (on import aliases, on `from ... import` names, and on the `"last"` string), but
it is green in the tree as committed, so a reader has only this note for that evidence.

## 3. `test_learning.py` is a fixture-shaped change detector

Its canary asserts that an ablation moves the mean gate weight by more than 0.1 on a seeded synthetic fixture after
eight epochs. That is a training-dynamics assertion: a different torch build, BLAS, or thread count can move it
without anything in this repository having changed. It is the one test in the suite whose failure would not mean a
break. A tolerance derived from repeated runs would make it a check; the number as written is a snapshot.

## 4. No pinned environment

`requirements.txt` is `torch>=2.0`, `numpy>=1.24`, `pytest>=7.0`, and the README says "tested on 2.14.1". The suite
was run here on the interpreter's installed torch and passed, but a reader cannot reproduce that environment from
this repository. A lockfile or an exact-version note is the mechanical fix; not made, because it pins a decision
the author has to own.

## 5. What was applied, and what was skipped

| skill | applied | skipped |
| --- | --- | --- |
| test-driven-development | read the suite against "every test names the break it catches"; findings 1-3 above come from it | the red-first procedure cannot be applied retroactively to code written before the pass |
| writing-good-tests | finding 3 (change detectors), finding 2 (mirror/snapshot) | mock guidance: the suite uses no mocks |
| verify-evidence | nothing to verify: the repository ships no figure and no result number; the only numbers are the synthetic fixture's, and they are labelled as such | the plotting and image-crop routines, which have no subject here |
| torch-geometric review | finding 4, from its "state the tested stack" standard | the PyG API material: this repository imports `torch`, not `torch_geometric`, and adding it would be a dependency it does not need |
| pytorch-lightning | seed and determinism practice, already followed (`torch.manual_seed` and `np.random.seed` in `src/main.py`) | the framework itself: converting this repository to Lightning is a rewrite, not a review |
| research-loop / research-intelligence | the negative-result standard: the README's "No result exists yet" and the falsifier's refusal to print ALIVE without F3 already meet it | literature search and ideation material, which belongs to the paper, not to this code |
