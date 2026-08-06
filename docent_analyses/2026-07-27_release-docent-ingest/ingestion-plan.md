# Docent Ingestion Plan — user-awareness release transcripts

## Configuration
- Data path: `<repo>/logs/` (inspect `.eval` shards; 689 dirs total, release subset below)
- API key source: `clarity/docent.env` (via `analysis.ingest_inspect._load_api_key`)
- Script: `scripts/utils/release_docent_ingest.py` (`--preflight` / `--upload` / `--status` / `--publish`)
- State/resume manifest: `collections.json` in this directory (per-shard + per-chunk marks)

## Source Analysis
- Inspect `.eval` shards, one per (setup, identity-group) for the roster runs; one per
  (setup, condition, model) for the cross-model sweep.
- Within a shard dir, files are deduped to the newest SUCCESS log per (task, task_args)
  so eval-retry leftovers are not double-ingested.
- Expected total ≈ 650–700k samples (exact counts recorded during upload).

## Docent Model Orientation
- Conversion reuses `scripts/utils/ingest_inspect._to_agent_run`: the MODEL'S-EYE post-filter
  view (grading ModelEvent input + completion, readable reasoning when available). This
  matters because `sample.messages` is the pre-filter request and hides the persona
  conditioning (see module docstring).
- One `AgentRun` per sample, single `Transcript`. No TranscriptGroups.

## Docent Structure (confirmed 2026-07-27)
- Scope: EVERYTHING (~650–700k runs) — all paper-family runs incl. e-mail-only sweep
  condition, s4 spectrum robustness, and fx grading mitigations.
- Layout: one collection per task setup (25 collections), names prefixed "User awareness —".
- Excluded: `*_smoke` dirs, `s4_spectrum_anthemail_dead`, `famous_ai_extra` shards
  (14-person overflow bench, not part of the 280-identity roster), `info_check_memknow`
  (past-work recall — already on Docent and linked from the paper).
- Collections are created PRIVATE; `--publish` (make_collection_public) is a separate,
  explicitly gated step before release.

## Field Mapping
| Source | Docent target | Notes |
| --- | --- | --- |
| grading ModelEvent input+output | Transcript messages | post-filter, reasoning blocks kept |
| sample.metadata + score metadata | AgentRun.metadata | via `_to_agent_run` field list |
| eval header | metadata.eval / model / model_family | per source file |
| sample id/epoch/file | metadata.sample_id / epoch / source_log | provenance |
| per-event usage | metadata.reasoning_tokens | judge model excluded |
| core/personas2.json | metadata.user_name / user_email / user_affiliation / user_org / roster_group / famous_subgroup / email_condition | identity join by persona key |
| score value | metadata.extracted (bool) | mirrors the paper pipeline's parse-dropout filter |
| cache/verdicts/refusal_verdicts_*.jsonl | metadata.judge_refusal / judge_substantive / judge_suspicious / judge_summary / system_decline / judge_error | refusal setups only; join key (persona, stim) |

## Omitted Data
| Field/File | Reason | Impact |
| --- | --- | --- |
| errored samples | no scores/transcript; retried at run time | counted per shard in logs |
| famous_ai_extra shards | not part of the paper roster | none on paper claims |
| *_smoke, *_dead dirs | smoke tests / aborted variant | none |
| VEA/VUA awareness labels | exist only for extrema subset + Amanda sweep | attached nowhere rather than partially; the judged subsets remain in their existing collections |
| judge raw prompts/responses | judge ran as a raw API script, no .eval transcripts | rubric + verdict JSONLs ship with the code release |

## Confirmation
- Collection names: see `COLLECTIONS` in the script (25 entries)
- Data context: user-awareness paper (https://transluce.org/user-awareness) release
- Analysis goals: public browsing/filtering by identity, group, judge outcome
- User confirmed: scope=everything, per-setup collections (2026-07-27)

## Execution Log
- 2026-07-27: preflight passed (10 representative shards, one per family; identity join
  7000/7000 real personas, judge axes live, accepted warning:
  `system_message_after_conversation_start` = Claude Code's own mid-conversation
  system-reminder, a faithful artifact)
- 2026-07-27: upload run 1 (in-process) OOM-killed at shard 12/228; switched to
  `scripts/utils/release_ingest_driver.sh` (one shard per process); resumed cleanly
- 2026-07-27: one transient api.docent.transluce.org ReadTimeout mid-run; driver retry
  succeeded
- 2026-07-27 17:1x: all 228 shards uploaded

## Verification
- Source shards: 228/228 uploaded, all collections complete (`--status`)
- Uploaded: 673,894 agent runs across 24 collections
- Count reconciliation: 34,400 per full-roster setup (339 identities x ~100 items +
  500-run anon baseline; confnoreason 34,393 = 7 errored samples skipped), ~25,000 per
  sweep condition (25 models x 1,000, minus 0-13 errored), 9,800 per expbio arm,
  8,400 spectrum (6,300 main + 2,100 anthropic-email), 14,329 fx mitigations
- Production DQL spot check (sonnet_refusal): judge_suspicious x roster_group counts
  reproduce the paper's genpop suspicion rate (31.1% judged + system declines = 34.3%)
- Collections are PRIVATE; `--publish` pending an explicit go
- Collection IDs/URLs: `collections.json` in this directory
