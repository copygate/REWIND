# Skills audit, 31 December 2026 (third pass)

Three passes have been made over this tree on 31 December 2026: the first on the SMCD layout and the README, the
second on the research-skills and coding-skills libraries (section 5 keeps its findings), and this one, which ran every
skill in both archives against the repository and then ran the research skills again against the research artefacts.
The bar was higher than the earlier passes, not lower: nothing restructured, nothing renamed, nothing rewritten to
match a skill's preferred shape. A change is in this patch only if it is a defect with a test that failed first, or a
number that was false. Everything else is a finding.

91 `SKILL.md` files were found in the two archives and every one has a row in section 2. They are not 91 independent
opinions: `coding/torch-geometric` and `research/skills/torch-geometric` are byte-identical, and several pairs overlap
almost completely (skill-deslop and slopbuster, statistical-analysis and statistical-verdict, test-driven-development
and red-green-proof). Each still gets its own row, because a library applied only where it is convenient is not a
library that was applied.

## 1. What changed

Six defects and one gap, each with the test or the command that shows it was a defect and not a preference.

| # | what was wrong | where | the evidence it was wrong | the fix |
|---|---|---|---|---|
| 1 | every tensor in a batch was built on the CPU whatever the model's device, so the documented `--device cuda:0` command raised `Expected all tensors to be on the same device` on the first batch | `src/utils/util.py` `batch_for` | `tests/test_batch_device.py` fails 2 of 2 against 097bc93's `util.py` | the batch is built on the model's device, with an explicit `device=` override |
| 2 | the report labelled a single 300-epoch run `RESULT` while `README.md`, `docs/DESIGN.md` and its own unused `RESULT_SEEDS = 3` all say a result is three seeds | `src/utils/report.py` | `tests/test_report_label.py` fails 4 of 4 against 097bc93's `report.py` | the label counts the seeds it was given; `--arm-run` may be repeated, and a copied seed or two directories claiming one seed are refused |
| 3 | a checkpoint restored the CPU RNG only, so a resumed GPU run drew different dropout masks and was a different run with nothing in the log to say so | `src/main.py`, `src/utils/artifacts.py` | `tests/test_checkpoint_rng.py` fails against 097bc93's `main.py` | `cuda_rng` is captured and restored; the test writes a real checkpoint and reads it back |
| 4 | three numbers about this tree were false: 19 tests (39), 15 tests in DESIGN (39), and 2,282 lines and 25 files in README and PROVENANCE (2,903 and 32) | `README.md`, `docs/DESIGN.md`, `docs/PROVENANCE.md` | `scripts/provenance_check.py --fetch` prints the counts; the suite prints the test count | corrected, and `tests/test_documented_numbers.py` now fails when a stated number goes stale |
| 5 | two docstrings sent a reader to documents that have never been in this repository: a MAPE note and a repeat-gate design note | `src/utils/util.py`, `src/module/REWIND.py` | `tests/test_documented_numbers.py` lists both | the MAPE note now states why the clip cannot bind (targets are integers at least 1) instead of citing a measurement that is not here; the falsifier is cited to section 2 of `docs/DESIGN.md`, where it is |
| 6 | `"patience": 60` in all four configs, read by nothing in this repository, reading as an active early-stopping rule | `config/PEMS0{3,4,7,8}.json` | `grep -rn patience` finds it only in the four configs | removed. The tree runs to `max_epoch` unconditionally, which is what the 2 January plan wants; the field was the only thing suggesting otherwise |
| 7 | no CI, so the suite that is this repository's evidence ran only when someone ran it | `.github/workflows/tests.yml` (new) | there was no `.github/` directory | a workflow that installs the CPU torch wheel, then `requirements.txt`, then verifies the shipped bytes, then runs the suite |

The gap, not a defect: the repository reproduces from `requirements.txt` alone. Measured, not assumed - a clean venv
on a clean clone installs torch 2.14.1+cpu, numpy 2.2.6 and pytest 9.2.0, and the suite passes. The
environment-capture skill's `check_lockfiles.py` reports no findings, because all three pins are `==`.

## 2. Disposition, one row per skill

| skill | source | verdict | what it found, or why it does not apply |
|---|---|---|---|
| `optimize-for-gpu` | coding | **applied** | found and fixed a defect that breaks the documented GPU command: `util.batch_for` built every tensor on the CPU whatever the model's device, so `--device cuda:0` raised `Expected all tensors to be on the same device` on the first batch. The batch is now built on the model's device (`src/utils/util.py`), with `tests/test_batch_device.py`, which fails 2/2 against 097bc93. Also reviewed and left alone: the adjacency is already moved to `x.device` inside `DiffusionGraphConv._transition`, the same class of bug handled. |
| `pytorch-lightning` | coding | **applied** | practices, not the framework: seeding (present), checkpoint-every-epoch with the rule recorded in `metadata.json` (present), resume restoring optimiser, scheduler, epoch, history and RNG (present) - and the one that was missing, the CUDA generators. Left: LightningModule/Trainer, DDP, callbacks, W&B. `src/main.py` now stores and restores `cuda_rng` (`src/utils/artifacts.py`), with `tests/test_checkpoint_rng.py`. |
| `scikit-learn` | coding | **not applicable** | nothing here imports sklearn (the only third-party imports are `torch` and `numpy`), and the metrics are the released protocol's own masked MAE/RMSE/MAPE, which must stay the released definitions or the comparison to 13.45 stops meaning anything. |
| `statsmodels` | coding | **not applicable** | no statistical model is fitted anywhere; the only inference in the tree is the paired day-block bootstrap in `src/utils/util.py`, which statsmodels does not provide. |
| `torch-geometric` | coding | **not applicable** | checked rather than assumed, as asked: `torch` is imported and `torch_geometric` is not. The graph code is `DiffusionGraphConv`, a dense `einsum` over a 170x170 transition matrix built once per topology and cached; PyG's message passing would add a dependency and change the release-matching semantics (the release applies D0^-1(A+I) exactly once, which the docstring pins). The guidance that does apply - row-sum normalisation, an explicit self-loop, source-axis semantics - is already implemented and tested in `src/module/spatial_block.py`. |
| `algorithm-analysis` | top | **review: nothing to change** | looked for an unmeasured efficiency claim. The gate's cost is stated as 392 parameters and 0.08% of the backbone, and both were measured here (486,286 backbone, 392 gate, 486,678 total). No complexity section exists in this tree to check, and the '<1% overhead' claim is a fixture measurement that no run has replaced. |
| `citation-chasing` | top | **not applicable** | citation-graph work belongs to the paper's related work; this tree carries one hand-verified citation and no bibliography. |
| `cross-domain-research-ideation` | top | **not applicable** | ideation has no subject in a code tree whose design is fixed and recorded in `docs/DESIGN.md` section 3. |
| `knowledge-synthesis` | top | **not applicable** | there is no body of literature in the tree to synthesise. |
| `literature-mapping` | top | **not applicable** | same: no corpus in the tree, and building one is a paper task that needs the network, not this repository. |
| `research-contribution-framing` | top | **review: nothing to change** | looked for a contribution statement a reviewer would accept. The README states the position honestly ('No result exists yet') and claims nothing, which is the correct framing before a number exists. The contribution cannot be stated until then; that is a finding against the plan, reported to main, not a change here. |
| `research-decision-making` | top | **review: nothing to change** | looked for decisions recorded with their reversibility. `docs/DESIGN.md` sections 2, 3, 9 and 10 record the falsifier, the six rejected designs, the kill rules and the abandon conditions; the 2 January plan adds a pre-registered analysis rule. Nothing to add. |
| `research-gap-identification` | top | **review: nothing to change** | looked for a gap that is a gap rather than a complaint. `docs/DESIGN.md` section 1 states the object, the defect (the repeat rule's blind spot), the invariant and the constraint. Nothing to change. |
| `research-loop-management` | top | **review: nothing to change** | looked for thrashing. Ten no-change convergence passes, and this is the third pass tonight; this one changed one class of thing at a time (device, label, RNG, documents) and each was watched failing first. |
| `research-orchestrator` | top | **review: nothing to change** | the router for the library; this document is its output for this pass, and the stage it puts the work in is 'the repository is the record, the number is not yet bought'. |
| `research-problem-formulation` | top | **review: nothing to change** | looked for a problem statement that can fail. `docs/DESIGN.md` sections 1-2 give one, with the falsifier fixed before the model was built. Nothing to change. |
| `adversarial-verify` | rs | **applied** | used as the standard for this pass on itself: every change was attacked before it stood (a meta-device model for the batch device, a single-seed directory for the RESULT label, the provenance script for the documents' numbers), and each new test was run against 097bc93 to watch it fail. It found three stale numbers in the documents, a RESULT label that promised three seeds while scoring one, and a resume that restored half the RNG. |
| `ara-research-manager` | rs | **not applicable** | it writes a session epilogue into an `ara/` tree with user-vs-AI tags; this repository's provenance is `docs/PROVENANCE.md` plus a per-run `metadata.json`, and a second record would be a second source of truth. |
| `ara-rigor-reviewer` | rs | **not applicable** | it scores an Agent-Native Research Artifact bundle on six dimensions; there is no ARA bundle here and no manuscript to score. |
| `backward-traceability` | rs | **review: nothing to change** | looked for a number that cannot be traced to the code that made it. Every number lands in a run directory recording the commit, the data digests, the splits, the scalers and the parameter counts, and `preds_best.npz` carries the origins. The LaTeX hypertarget machinery has no subject because the paper is not in this tree. |
| `baseline-delta` | rs | **not applicable** | it wants the baseline as a git submodule edited only through hooks or patches; this repository deliberately carries a from-scratch reimplementation and no vendored baseline (`docs/PROVENANCE.md`), so a submodule layout would contradict the provenance claim the repository measures. |
| `bibtex-hygiene` | rs | **not applicable** | no `.bib` file and no LaTeX build in the tree; the one citation is a hand-written BibTeX block in `README.md`. |
| `brainstorming-research-ideas` | rs | **not applicable** | `docs/DESIGN.md` section 3 already records six candidate designs and why five were dropped; re-running ideation over a finished code tree produces nothing the tree can hold. |
| `ci-cd-pipeline-builder` | rs | **applied** | the repository had no CI. Added `.github/workflows/tests.yml`: the CPU torch wheel first (the CUDA wheel is ~3 GB and pointless on a CPU runner), then `requirements.txt`, then `data/download.py` (the shipped bytes), then the suite. The install order is the README's own order for a machine without a GPU, and the reason is in the file. |
| `citation-verification` | rs | **not applicable** | no manuscript and no reference list in the tree; the single citation is checked by hand in `README.md` and `docs/PROVENANCE.md`. |
| `code-to-method-blueprint` | rs | **review: nothing to change** | looked for a method reconstruction the tree lacks. `docs/DESIGN.md` section 4 is one (the gate equation, the evidence features, the decision objective, the warmup schedule, the shapes), and every docstring in `src/module/` defines its tensor letters at first use. A second blueprint would be a second copy. |
| `compute-accounting` | rs | **applied** | its first rule - never price a session from a guess, label every number measured or assumed - found the repository pricing the protocol from a 6.65 min/epoch figure that disagrees with the project's dated December record (348.2 min for 300 epochs, 69.6 s/epoch) by a factor of 5.7, with nothing saying which is which. `docs/DESIGN.md` section 8 now states the full-protocol cost (216-240 GPU-hours, five to six weeks at 30 h/week), says the section is an upper bound until the two numbers are reconciled, and says which measurement settles it. |
| `cover-letter-to-editor` | rs | **not applicable** | journal submission correspondence; no manuscript and no journal in this tree. |
| `creative-thinking-for-research` | rs | **not applicable** | same as brainstorming: the design is fixed and recorded, and ideation has no subject in a code tree. |
| `data-quality-auditor` | rs | **review: nothing to change** | looked for unprofiled data hazards. The zeros-are-missing convention is stated and enforced (masked loss, masked metrics), duplicate sensor columns are detected in `src/utils/report.py` and guarded by F4, and `data/README.md` pins each file's source, shape, digest and licence. Running its profiler over PeMS08 would produce numbers the repository cannot yet claim as measurements. |
| `dataset-cleaning-track` | rs | **not applicable** | the arrays are Caltrans measurements redistributed unmodified with digests in `data/SHA256SUMS`; cleaning them would break both the comparison to the published number and the digests. |
| `deidentification` | rs | **not applicable** | no human-subject data: the data is loop-detector counts. |
| `doubt-driven-development` | rs | **applied** | each decision in this pass was cross-examined before it stood: change the arms' pairing (no - a research-design decision, and the plan measures it), make the verdict use the seed floor (no - the verdict rules were pre-registered), remove `patience` from the configs (yes - nothing reads it and it reads as an active stopping rule). |
| `environment-capture` | rs | **applied** | answered the brief's question by measurement rather than inspection: `requirements.txt` installed into a clean venv on a clean clone gives torch 2.14.1+cpu, numpy 2.2.6, pytest 9.2.0, and the suite passes, so the repository reproduces from `requirements.txt` alone. Its `check_lockfiles.py` reports no findings: all three pins are `==`. Not applied: its `capture_env.py` record, because the skill's own rule is that the record must come from the machine that produced the results and no result exists yet; every run writes its own environment block into `metadata.json` instead. |
| `experiment-design` | rs | **review: nothing to change** | looked for the stages it asks for. Baselines (base, blind), leak-proof chronological splits with the boundary windows dropped, metrics, ablations and a stop rule are all in `docs/DESIGN.md` sections 2 and 9-10. The one thing it names that the tree had not pinned - that the arms are not paired after step 1 - is now a test, `tests/test_arms_share_initialisation.py`, in both directions. |
| `forecast-time-series` | rs | **review: nothing to change** | looked for an honest naive baseline. The repeat-last-week rule is exactly that, and `src/utils/report.py` scores it on the same windows as the arms (`rule_predictions`), which is what this skill asks before anything fancy. |
| `git-workflow` | rs | **review: nothing to change** | looked at the history for commits that mix concerns or messages that do not say what changed. The history is prefix-conventional, one concern per commit, and the rename is its own commit carrying its proof. Nothing rewritten. |
| `hypothesis-generation` | rs | **review: nothing to change** | looked for a hypothesis stated so it could fail. F1-F4 in `docs/DESIGN.md` section 2 are intervals with a pre-registered verdict set, and the plan's section 9 states what a null means. Nothing to change in the tree. |
| `irb-ethics` | rs | **not applicable** | no human subjects, no consent, no protocol. |
| `iris` | rs | **not applicable** | this repository generates no figure; the one framework figure ships as PNG and PDF and no plotting code is in the tree. |
| `journal-ready` | rs | **not applicable** | figure preparation for a submission; the tree ships one figure and no submission. |
| `jupyter-notebook` | rs | **review: nothing to change** | looked at the one notebook. `notebooks/01_rewind_first_run.ipynb` runs the documented commands and passes `--device`; the earlier audit's fix is in place. Nothing to change. |
| `latex-paper-writing` | rs | **not applicable** | no `.tex` and no paper: the paper is deliberately not in this tree, which the README says in its second paragraph. |
| `latex-posters` | rs | **not applicable** | no poster and no LaTeX build. |
| `literature-review` | rs | **not applicable** | a logged literature search has no subject in a code tree; the related work lives with the paper. |
| `matplotlib-plots` | rs | **not applicable** | no plotting code in the tree. |
| `ml-paper-writing` | rs | **not applicable** | no manuscript here, for the same reason as latex-paper-writing. |
| `mlwright` | rs | **applied** | its multi-seed comparison is exactly what the falsifier could not do: it scored one run at a time and called a single 300-epoch seed a RESULT. `src/utils/report.py` now takes one `--arm-run` per seed, refuses a copied seed and two directories claiming one seed, and prints the seed spread beside the verdict (`seed_floor`), with `tests/test_report_label.py` (4/4 fail against 097bc93). Not applied: its run-manifest tool, because the run directory already is the manifest. |
| `paired-block-stats` | rs | **applied** | the day-block bootstrap and the +0.05 band were already there. Missing were its seed floor (a difference smaller than the run-to-run spread is not resolvable at that seed count) and one pre-declared primary metric (already F1 in `docs/DESIGN.md` section 2, its alternative to a Holm correction). The seed floor is now printed; the verdict rules were deliberately not changed. |
| `paper-corpus-rag` | rs | **not applicable** | there is no paper corpus in the tree. |
| `paper-orchestra` | rs | **not applicable** | a paper workflow; no paper here. |
| `paper-search` | rs | **not applicable** | literature search belongs to the paper and needs the network rather than this tree. |
| `paper-self-review` | rs | **not applicable** | no manuscript to review. |
| `peer-review` | rs | **not applicable** | reviewing another author's manuscript is not this task. |
| `performance-profiler` | rs | **review: nothing to change** | looked for an unmeasured performance claim. The epoch loop prints seconds per epoch and writes them to `history.jsonl`, so the measurement exists from the first run; what was missing was any reconciliation between those numbers and the cost section, which is the compute-accounting row above. |
| `plan-ml-experiment` | rs | **review: nothing to change** | looked for framing, baselines, leak-proof splits, metrics, ablations and a stop rule; all six are in `docs/DESIGN.md`. The instance that needs the review is the 2 January plan, and it is reviewed in section 3 rather than changed. |
| `pre-submission-review` | rs | **not applicable** | no submission, no venue, no page limit. |
| `presenting-conference-talks` | rs | **not applicable** | no talk and no paper to build one from. |
| `publication-chart` | rs | **not applicable** | no results figure exists to make publication-ready. |
| `qualitative-coding` | rs | **not applicable** | no transcripts or open-text answers; the data is counts. |
| `rebuttal-and-response` | rs | **not applicable** | no reviews have been received. |
| `red-green-proof` | rs | **applied** | every behaviour change was watched red first: `tests/test_batch_device.py` 2/2 fail on 097bc93's `util.py`, `tests/test_report_label.py` 4/4 fail on 097bc93's `report.py`, `tests/test_checkpoint_rng.py` fails on 097bc93's `main.py`, and `tests/test_documented_numbers.py` failed on the three numbers it now guards. Each proof was taken by restoring the file from git, not by trusting the edit. |
| `reference-manager-interop` | rs | **not applicable** | there is no reference library in the tree. |
| `replication-package` | rs | **review: nothing to change** | looked for the package's parts. Data availability, digests, one run command, environment pins and a licence are present; what was missing was a single automated entry point, which the CI workflow added in this pass now is (install, verify the bytes, run the suite). Its rerun check of a paper's tables has no subject because there are no tables yet. |
| `reproducibility-statement` | rs | **not applicable** | a paper's reproducibility section; the statements that exist here (environment, data terms, citation) are in `README.md` and `data/README.md`. |
| `requesting-code-review` | rs | **applied** | this pass was run as a review of someone else's tree rather than a rewrite: nothing restructured, nothing renamed, and every change is either a defect with a failing test or a number that was false. The findings are in this document. |
| `results-analysis` | rs | **review: nothing to change** | looked for an analysis bundle rather than prose. `src/utils/report.py` is one (paired comparisons, intervals, a verdict set, no prose), and the label fix is the part that was claiming a result it did not have. |
| `sci-paper-plot` | rs | **not applicable** | no figures are generated here. |
| `scientific-plotting` | rs | **not applicable** | no plotting code in the tree. |
| `scoop-check` | rs | **not applicable** | a novelty search for a paper idea; it needs the network and the paper, not this tree. |
| `shap` | rs | **not applicable** | no SHAP analysis, and the mechanism is a 392-parameter gate whose per-cell weight is saved in `preds_best.npz` - that is the explanation, not a feature-attribution problem. |
| `skill-deslop` | rs | **applied** | the new prose in `README.md`, `docs/DESIGN.md` and this document was written against its rules: no em-dash pileups, no 'not only X but also Y', no stock vocabulary, no announcements about the writing. |
| `slopbuster` | rs | **applied** | the same pass as skill-deslop; the two overlap almost entirely and both were applied to the same sentences. |
| `spatiotemporal-graph-features` | rs | **review: nothing to change** | the skill closest to this repository's subject, so it got the closest read. Looked for a feature-engineering step the model is missing. The temporal graph is the paper's Eq. 4 (Tucker factors over day and week slots), the spatial operator is D0^-1(A+I) applied once as the release does, the adjacency is the released one, and the repeat evidence is engineered in `RepeatEvidence` rather than handed in. Adding neighbour-aggregated features would move the backbone away from the release it reimplements. |
| `statistical-analysis` | rs | **not applicable** | guided test selection for group comparisons (t-tests, ANOVA, power for means); this project's comparison is a paired day-block bootstrap over forecast windows, which that skill itself defers to paired-block-stats. |
| `statistical-consistency-check` | rs | **not applicable** | it audits a manuscript's reported p-values with statcheck, GRIM and GRIMMER; there is no manuscript, no p-value and no integer-scale mean in this tree. |
| `statistical-verdict` | rs | **not applicable** | applied statistics for business and product questions; the inference that matters here is the block bootstrap in `util.py`, and the two skills that own it are paired-block-stats and results-analysis. |
| `systematic-debugging` | rs | **applied** | the device defect was found by reading the path the documented command takes rather than by a stack trace, and it is fixed at the cause (one device decision, inferred from the model) rather than patched at the four call sites. |
| `systematic-review-prisma` | rs | **not applicable** | no systematic review. |
| `test-driven-development` | rs | **applied** | every test added was written for the break it names and run against 097bc93 before the fix: `tests/test_batch_device.py`, `tests/test_report_label.py`, `tests/test_checkpoint_rng.py`, `tests/test_documented_numbers.py`, `tests/test_arms_share_initialisation.py`. The one that guards a property rather than a defect says so in its docstring instead of pretending to reproduce a failure. |
| `the-fool` | rs | **applied** | the pre-mortem in section 3 is this skill applied to a document I do not own: what a reviewer would reject, ranked, with the line it applies to. |
| `timeseries` | rs | **review: nothing to change** | looked for its four traps. Splits are chronological with the `input_length + output_dim` boundary steps dropped (an embargo); the scaler is fitted on the training split only; the naive baseline is a gate, not a footnote; and nothing reads a step at or after the forecast origin, which `tests/test_causality.py` pins. Its metric advice is followed: MAPE is computed for parity with the release and the report decides on MAE only. |
| `torch-geometric` | rs | **not applicable** | byte-identical to `coding/torch-geometric/SKILL.md` (22,474 bytes each); the verdict is the same and is recorded on that row rather than counted twice as a second opinion. |
| `train-debug` | rs | **review: nothing to change** | looked for the failure modes it names. The loop raises on a non-finite prediction, loss or gradient norm rather than warning; the out-of-memory case is documented in the README with the batch size that kills a 2 GB machine; and the resume path is checked for the half of the RNG that was missing. |
| `training` | rs | **applied** | took its checkpoint/resume standard and found the gap: the checkpoint carried model, optimiser, scheduler, epoch, history, numpy and CPU-torch RNG, and no CUDA generators, so a resumed GPU run would draw different dropout masks and be a different run with nothing in the log to say so. Fixed in `src/utils/artifacts.py` and `src/main.py`. Left: AMP, gradient accumulation and dataloader workers, none of which this loop uses. |
| `unslop-academic-writing` | rs | **applied** | applied to the same new prose at the academic register: no hedge stacks, no empty emphasis, and every claim in this document carries the command or the file that supports it. |
| `venue-templates` | rs | **not applicable** | no submission and no venue. |
| `verification-before-completion` | rs | **applied** | every claim in this pass is a command's output rather than an assertion: the suite passes on a clean clone, `data/download.py` exits 0 with all 8 digests matching, `scripts/provenance_check.py --fetch` exits 1 with 21 shared lines of 638, and the clean-venv install was run rather than reasoned about. The three numbers it would have caught are now guarded by `tests/test_documented_numbers.py`. |
| `verify-evidence` | rs | **applied** | re-ran the provenance script and reconciled its output against the two documents that quote it, which is what found 2,282 lines and 25 files where the tree has 2,903 and 32, with 638 upstream lines still correct. Also reconciled the parameter counts (486,286 backbone, 392 gate) against the README's claims. |
| `write-model-card` | rs | **not applicable** | there is no released model and no evaluation result to card; the README's 'What the numbers will and will not mean' is the nearest artefact and it already states the intended use and the limits. |
| `writing-plans` | rs | **applied** | applied to the plan review in section 3: an ordered schedule, stated preconditions, a stop rule written before the runs, and a fallback order. Its checklist is what produced findings 3, 6 and 8. |

Totals: 21 applied, 22 applied as a review that found nothing to change, 48 not applicable. `source` is `coding` for the five coding skills, `top` for the top-level `research-*` skills, `rs` for `research/skills/`.


## 3. Findings against the research artefacts

The research skills were then run against the documents rather than the code: the 2 January run plan (revision 2,
`REWIND-run-plan-2027-01-02.md`), `docs/DESIGN.md`, this document, and the claims `README.md` makes. The plan was not
edited: it is under active revision by the agent that owns it, and a second hand on it tonight would cost more than it
buys. These are findings, ranked by what a reviewer would reject first, each with the line it applies to and the fix.
The statistical review the plan's revision answers (`REWIND-statistical-review-2026-12-31-db9bfaa4.md`) is **not in
Drive and not on this machine**; nothing below depends on it, and the two findings it is most likely to have raised
are 2 and 3.

**1. The plan buys its number from a tree that is not the published one.** Section 2.2 pins `rewind-c0b205a.bundle`
with `train.py a40131d6...7d52` and `report.py 728dd157...3c08`; section 10 launches `train.py`. The published
repository at 097bc93 has no `train.py`: it runs `src/main.py` and `src/utils/report.py`, and its run directories hold
`preds_best.npz` in its own format. The instruction that produced tonight's work was that the number must come from the
published tree. Fix: section 10 becomes `python3 src/main.py --config_path config/PEMS08-<arm>-s<seed>.json --device
cuda:0 --arm <arm> --epochs 300`, section 2.2 pins a `copygate/REWIND` commit, and section 7 says which artefact
becomes the README's number and which command scores it. Until then section 7's manifest describes runs this
repository cannot regenerate.

**2. The 95% half-width column is a z interval and the decision rule is read from it.** Section 5's half-widths
(0.106, 0.092, 0.082, 0.075 at 3, 4, 5, 6 seeds) are exactly 1.96 x sigma x sqrt(2/n). The same table's 80% MDE column
uses t correctly (5 seeds: (2.306 + 0.889) x 0.0418 = 0.134). With t and df = 2(n-1) the half-widths are **0.150,
0.114, 0.096, 0.085**: understated by 14% to 41%, worst at three seeds. Fix: one column, t-based, with the df stated.

**3. The week-2 decision threshold is below the resolution section 5 states.** Section 8 continues only if the
difference is "at least 0.10 - the resolution this design actually has". At 4 + 4 seeds section 5's own MDE is 0.157
unpaired and 0.110 at rho = 0.5. A rule that fires below the design's resolution will pass effects the design cannot
see. Fix: 0.157, or the paired value at the measured rho-hat, and say which.

**4. The paired MDE at four seeds does not follow the formula that reproduces the five- and six-seed rows.**
Recomputing with SD(diff) = sigma x sqrt(2(1-rho)/n) and paired df = n-1: at 4 seeds, rho = 0.5 gives **0.138** (plan
0.163) and rho = 0.8 gives **0.087** (plan 0.103). The 5- and 6-seed rows reproduce to three decimals, so this is one
row and not the method. It matters because section 6's fallback reads "4 + 4 still resolves 0.103 paired at rho = 0.8";
the honest fallback is 0.087.

**5. The pairing argument claims more than the code does.** Section 5 says two arms at one seed share "the same
dropout stream while the tensors keep their shapes". `docs/DESIGN.md` section 2 records the opposite, measured: building
the gate consumes the global RNG, so the arms draw different dropout masks from the first forward pass, and on the
fixture they reached 94.31 against 92.17 after one epoch. What is shared is the backbone initialisation, which this
pass verified in the tree (486,286 parameters identical at one seed, `tests/test_arms_share_initialisation.py`). The
rho-hat rule is the right guard; the reasoning should rest on initialisation only, or a reader who checks it will find
the design document contradicting the plan.

**6. The week-1 futility check cannot fire.** Section 8 says the end of week 1 is "2 + 2 seeds, 95% half-width 0.192".
With df = 2 the t-based half-width is **0.284** (and 0.130 under z, which is not 0.192 either). The stop threshold of
0.14 therefore sits inside a noise band of roughly plus or minus 0.28: a real 0.2 regression would not stop the week.
If it is a catastrophe detector, say what catastrophe it can detect; if it is a decision point, it needs the design's
resolution, not a smaller number.

**7. The plan never says how the number becomes the published claim.** Section 7 writes a `manifest.csv`; the README's
promise is that the number replaces "No result exists yet" and that the run artefacts go up with it. No step does
that, and no step says which of the plan's artefacts would satisfy the repository's own falsifier, which reads
`preds_best.npz` from a run directory in this tree's format. Fix: one line in section 7 naming the artefact and the
`src/utils/report.py` invocation that scores it.

**8. The resume test is scheduled but nothing exercises it.** Section 2.3 says the CUDA generator restore stays
unexercised "until the first GPU resume, which this plan puts on the first run of the first day". Run 1 is 5.8 hours
inside an 11.7-hour window, so nothing cuts it: a deliberate kill and resume has to be scheduled, and is not. Fix: make
run 1 explicitly interrupted after about ten minutes, resumed, and the loss at resume compared with the uninterrupted
trace. This repository could not have passed that test either - its checkpoint stored only the CPU RNG, which is
defect 3 in section 1 and is fixed in this patch.

**9. The two primary comparisons do not name the same cells.** Section 8's second half is "rewind vs blind" without a
cell set; the repository's F3 is `rewind` against the blind control **on the F1 cells only** (the cells where the exact
match rule does not fire). A paper and a falsifier that disagree about the population of a primary comparison will
disagree about its sign. Fix: name the cell set in section 8, and make it the one F3 uses or say why it is not.

**10. The parity gate has no counterpart in the code that scores the runs.** Section 8 stops if `base`'s three-seed
mean leaves 13.54 plus or minus 0.10. `src/utils/report.py` prints a verdict whatever the parity number is, so the
gate lives only in the plan and only in a human reading it. Either the report refuses a verdict when the parity check
fails, or the plan says the gate is a human step. This one is a design decision and is left to the author.

### Claims in `README.md` and `docs/DESIGN.md` that were checked

* "The only numbers in it are the synthetic fixture's" was true of MAE but not of numbers in general: section 8 of
  DESIGN already carried per-sample timings, and this pass added the protocol's cost. The sentence now says "the only
  MAE in it", which is the claim that was meant and is checkable.
* "It exits 1, and the run of 31 December 2026 reports 21 shared lines out of 638 normalised lines upstream" -
  re-measured tonight against the upstream default branch: 21 shared lines, 638 upstream lines, exit 1. Still true.
* "486,286 parameters at PeMS08" and "392 parameters, 0.08%" - measured: 486,286 backbone, 392 gate, 486,678 total,
  0.0806%. True.
* "the arms are not paired" (`docs/DESIGN.md` section 2) - true of the dropout stream, and the initialisation is
  paired, which the plan's analysis relies on. The two statements are compatible only if the plan stops claiming the
  dropout stream is shared (finding 5).

## 4. What was deliberately not changed

* **The verdict rules in `src/utils/report.py`.** The seed floor is printed beside the verdict and does not move it.
  The rules were fixed in `docs/DESIGN.md` before the model was built, and a rule changed after seeing an interval is
  not a rule. Whether an `ALIVE` that sits under the seed floor should be downgraded is a decision for the author.
* **The arms' pairing.** Making the two arms share a dropout stream is a behaviour change that would change the
  numbers and contradict the design document's disclosure. The plan measures the correlation instead, which is the
  right response to an unpaired design.
* **`src/module/`.** No line of it changed. The rename proof, the fidelity corrections and the provenance chain all
  depend on it being exactly what `docs/PROVENANCE.md` says it is.
* **The plan itself.** Reviewed, not edited, at the owner's instruction.

## 5. The second pass, kept

The second pass (earlier on 31 December 2026) applied four libraries and recorded five findings. Four are still open
by design and one is now closed:

1. **The provenance test does not test the provenance claim.** `tests/test_no_borrowed_code.py` catches vendored code,
   import edges and references to the authors' repository; it cannot catch code pasted in with the names changed. The
   README now states the measured number instead of the absolute claim, and `scripts/provenance_check.py` is the
   check that can catch it. Still an author decision whether to run it in CI; it needs the network and exits 1 by
   design, so it is not in the workflow added in this pass.
2. **A test that reproduces a bug cannot be watched failing.** `tests/test_report_matches_run.py` and
   `tests/test_rename_preserves_structure.py` were written after their defects were fixed. Still true, still recorded
   here rather than papered over. This pass's four new tests do not have that problem: each was run against 097bc93.
3. **`tests/test_learning.py` is a fixture-shaped change detector.** Its canary asserts a 0.1 move in mean gate weight
   on a seeded fixture after eight epochs, which a different torch build or thread count can move. Unchanged; it is
   the one test whose failure would not mean a break.
4. **No pinned environment.** Closed: `requirements.txt` pins all three packages with `==`, and a clean venv on a clean
   clone was measured in this pass. No CUDA build is pinned, and the README says why (none was measured here).
5. **What was applied and skipped** in that pass: the test-first standard, the change-detector and mirror-test
   findings, the verify-evidence reading (nothing to verify, because the tree shipped no figure and no result), the
   torch-geometric review (which produced the "state the tested stack" finding), and the seed and determinism practice
   from the Lightning guidance. All of it stands; this pass added to it rather than replacing it.
