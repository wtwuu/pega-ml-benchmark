# R10 — Scope-limited final review

1. **MINOR — `docs/ai_log/step2.1-findings-closure.md:7`:** The version summary says code is at `f5a271a` and all later commits are docs-only, although `6e88a7f` changes `runner.py` and tests. This contradicts the later verification-run description and obscures the code actually reviewed. **Fix:** name `6e88a7f` as the final code commit and update the diff reference.

2. **MINOR — `docs/ai_log/step2.1-findings-closure.md:58`:** The historical observation says the README still claims fresh inference on every demo, but the subsequent README change corrected that wording. This creates a stale description of the current deliverable. **Fix:** label the observation as historical and note that `6a31d93` corrected it.

**Checked:** The local revision check accepts only 40 lowercase hexadecimal characters and refuses `main` for resume. Both changed tests are non-vacuous for their stated assertions: the force test verifies false versus true before comparing run IDs, and the branch test creates records then verifies read-only refusal. The force test exercises CLI override construction rather than executing the full CLI; the separate runner test checks that force targets the same run directory. The README and demo config now correctly distinguish rewriting predictions from replaying the persistent demo cache, assuming an empty cache for the first fresh run. The R7 disposition is correctly marked superseded. No evaluation-correctness blocker found within the requested scope.

**Verification:** Ran the non-integration test suite with Hugging Face offline flags, pytest cache disabled, and a dedicated `/private/tmp` base directory; all selected tests passed (exit 0).

**Verdict: PASS-WITH-FINDINGS**
