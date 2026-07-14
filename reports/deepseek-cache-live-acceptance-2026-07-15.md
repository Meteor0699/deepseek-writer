# DeepSeek Cache Live Acceptance Report

Date: 2026-07-15

## Result

**FAIL — live acceptance was not executed because `DEEPSEEK_API_KEY` was absent from the Process, User, and Machine environment scopes.**

No `.env`, shell profile, credential store, or unrelated configuration file was read. No credential value was printed or persisted.

## Configuration and call budget

- Model: `deepseek-v4-flash`
- Base URL: default `https://api.deepseek.com`
- Maximum allowed HTTP requests: 6
- Actual HTTP requests: 0
- Actual Chat Completions requests: 0
- Actual `/models` requests: 0
- Generated prose persisted: no
- Prompt text persisted: no

## Scenario results

| Scenario | Stable writer prefix SHA-256 | Live usage | Result |
| --- | --- | --- | --- |
| A — cold request | `6cc4214dfb54beaba0c6e50167be6c5ca8099f9727448035ad05fcaace55add4` | not available; request not sent | blocked |
| B — identical repeat | `6cc4214dfb54beaba0c6e50167be6c5ca8099f9727448035ad05fcaace55add4` | not available; request not sent | blocked |
| C — dynamic suffix changed | `6cc4214dfb54beaba0c6e50167be6c5ca8099f9727448035ad05fcaace55add4` | not available; request not sent | blocked |
| D — chapter ID and ChapterState changed | `e12f5db29b791f2ef25bcf923467a11c69778fc4c6d766c81c1d6e8e1480dcad` | not available; request not sent | blocked |

The A/B/C hashes were calculated locally from the production prompt builder and are byte-identical. Scenario C changes only the dynamic user suffix, so the stable system prefix remains unchanged. Scenario D changes both `chapter_id` and `ChapterState`; both fields are part of the stable prefix, so the hash changes. The current design therefore supports reuse within one unchanged chapter context but intentionally narrows reuse across chapters.

## Token usage and cache fields

No API response was received, so the following fields could not be verified against the live DeepSeek service:

- `prompt_tokens`
- `prompt_cache_hit_tokens`
- `prompt_cache_miss_tokens`
- `completion_tokens`
- `total_tokens`
- `cache_hit_rate`

No zero values were fabricated. The report uses “not available; request not sent,” which is distinct from a server response reporting zero cache hits.

## Offline implementation verification

The following targeted Mock/local suite passed: **49 passed**.

- Writer stages produce an identical stable system prefix for an unchanged `ChapterState`.
- Stage name, attempt, time, pipeline ID, absolute path, prose, and review text remain outside the stable prefix.
- Canonical `ChapterState` serialization is deterministic and preserves list order.
- Missing cache fields are represented as not reported, not as a 0% hit rate.
- Reported hit/miss values must sum to `prompt_tokens`.
- Local eval is excluded from model-token aggregation.
- Reused stages do not repeat model calls.
- Resume rejects altered inputs or outputs and preserves completed stages.
- `local + auto` passes a structurally valid chapter despite a heuristic score of `52.666667`.
- `model + auto` resolves to score gating in the tested pipeline logic.
- Revision count remains bounded by `max_revisions`.

Because no live pipeline ran, no live rewrite occurred. Actual rewrite reasons and live model-gate behavior remain unverified.

## Cost

- Actual tokens billed by this acceptance: 0
- Estimated cost: not calculated; no requests were made and the project has no verified pricing configuration.

## Remaining live acceptance work

After `DEEPSEEK_API_KEY` is made available as an environment variable to the Codex process, rerun the controlled acceptance with the same model and a hard six-request HTTP budget. The rerun must obtain actual server responses before deciding whether the result is PASS, PARTIAL PASS, or FAIL. A cache miss alone must not be treated as an implementation defect without first comparing prefix hashes, returned usage fields, model identity, and service behavior.
