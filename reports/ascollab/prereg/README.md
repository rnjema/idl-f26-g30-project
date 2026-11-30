# Pre-registration pack — iWildCam NCS / ASCollab program

One `prereg_<id>.json` per experiment card, committed **before the first run of that card**
(compendium §11.5 and Appendix A). Fields the protocol fills later start null/empty
(`proxy.epochs`, `cost_c_gpu_hours`, `lr.chosen`, `s`, `theta_eff`, `manifest_sha256`,
`git_sha`, `frozen_on`) and are completed by the step that produces them.

## Files

| File | Card | State |
|---|---|---|
| `prereg_X0_L1.json` | X0 — harness, timing, noise floor (gates G0, G2) | ready to freeze |
| `prereg_X1_L1.json` | X1 — slices and error-analysis replication (gate G5) | ready to freeze |
| `prereg_X2_L1.template.json` | X2 — baseline ladder and factorial (claims S1, S2) | **TEMPLATE** — freeze before the first X2 run |
| `prereg_candidate_arms.template.json` | X2b — candidate arms `winner+crop`, `winner+bs` + global-filter control, `uatt` (ViT lane) | **TEMPLATE** — freeze before the first candidate-arm run |
| `prereg_ILLUM1_AB1.template.json` | ILLUM1 — CLAHE + cross-camera FDA augmentation + illumination-equivariance loss on the AutoFT baseline lane (claims C1, C2) | **TEMPLATE** — freeze before the first ILLUM1 run; lane id AB1 provisional (AutoFT lane, not N1 L1–L3) |

## The freeze procedure

1. **Exactly one person owns freezing** — the stats lead by default (team runbook, "Roles
   and ownership"). Two people freezing different thresholds for the same card is the
   fastest way to invalidate a result. The owner records the hash.
2. **Freezing is a deliberate, announced act**, not a side effect of starting a run.
   Announce the freeze in the channel before launching the card's first run.
3. To freeze a card: fill the remaining null/empty fields (`lr.chosen`, `theta_eff`,
   `proxy.epochs`, `cost_c_gpu_hours` as applicable), set `manifest_sha256` (current slab
   manifest hash), `git_sha`, and `frozen_on`; compute the file's SHA-256; record that hash
   in the tracking sheet (`manifest_sha256` / prereg reference) and in the announcement.
4. **After the freeze the file never changes.** A threshold is never changed after its
   first run. Any departure goes to `../deviation_log.md` (append-only) — it is appended
   there, **never edited into the prereg**. The prereg's own `deviations` list stays empty
   unless the freeze owner copies a deviation-log entry verbatim with its date.
5. Templates (`*.template.json`) carry `"status": "TEMPLATE ..."`; on freezing, rename to
   `prereg_<id>.json` (dropping `.template`) and set `"status": "frozen"`.

## Referencing prereg ids in W&B

- Project: `idl-g30-loop`. Run name: `{lane}/{cell}/s{seed}` (e.g. `L1/A+L+R/s3`);
  group by `{lane}/{cell}` so seeds collapse (team runbook §7).
- **Tag every run with its track tag and its prereg id** — e.g. tags
  `nonstandard:arch` and `prereg_X0_L1`. The prereg id is the filename without `.json`
  (`prereg_X0_L1`, `prereg_X1_L1`, `prereg_X2_L1`, `prereg_candidate_arms`).
- The launch command carries the same id: `--prereg prereg_X2_L1`.
- Assertion A4 requires every run record to carry `prereg_id`, `manifest_sha256`, and
  `git_sha`; a run whose prereg id does not match a frozen file does not count.
