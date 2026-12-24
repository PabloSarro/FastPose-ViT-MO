# Paused training runs

Stopped by us to free GPUs for higher-priority runs, to be resumed later. Nothing was deleted: each
checkpoint (`last.pt`, written at the end of every epoch) is in the run folder
`$NAS_HOME/outputs/FastPose-ViT/runs/<stopped job>/<variant>/`.

## Paused 2026-11-25 18:14 UTC (user: low-priority settings), all resumed 2026-11-27 00:11 UTC

All are LM-O, 150 epochs. Time left = if it runs without interruption (as of the pause). Once a resumed job starts,
check the "Resumed from" line in its log against "Epochs saved".

| Variant | Change | Seed | Stopped job | Epochs saved | Time left | GPUs | Resumed as |
|---|---|---|---|---|---|---|---|
| `densex5m05` | mask weight 0.5 (`densex5`, 2×) | a | `lmo-m18-densex5m05-001` | 13 | 11.7 h | 1 | `lmo-m18-densex5m05-002` |
| `densex5m052` | mask weight 0.5 | b | `lmo-m18-densex5m052-001` | 8 | 11.9 h | 1 | `lmo-m18-densex5m052-002` |
| `densex5m20` | mask weight 2 | a | `lmo-m18-densex5m20-001` | 6 | 12.3 h | 1 | `lmo-m18-densex5m20-002` |
| `densex5m202` | mask weight 2 | b | `lmo-m18-densex5m202-001` | 2 | 12.6 h | 1 | `lmo-m18-densex5m202-002` |
| `densex5m50` | mask weight 5 | a | `lmo-m18-densex5m50-001` | none | 12.8 h | 1 | `lmo-m18-densex5m50-002` |
| `densex5m502` | mask weight 5 | b | `lmo-m18-densex5m502-001` | none | 12.8 h | 1 | `lmo-m18-densex5m502-002` |
| `densex5r05` | rotation weight 0.5 | a | `lmo-m18-densex5r05-001` | none | 12.8 h | 1 | `lmo-m18-densex5r05-002` |
| `densex5r052` | rotation weight 0.5 | b | `lmo-m18-densex5r052-001` | none | 12.8 h | 1 | `lmo-m18-densex5r052-002` |
| `densex5r20` | rotation weight 2 | a | `lmo-m18-densex5r20-001` | none | 12.8 h | 1 | `lmo-m18-densex5r20-002` |
| `densex5r202` | rotation weight 2 | b | `lmo-m18-densex5r202-001` | none | 12.8 h | 1 | `lmo-m18-densex5r202-002` |
| `densex5j15` | box jitter 15 % | a | `lmo-m18-densex5j15-001` | none | 12.8 h | 1 | `lmo-m18-densex5j15-002` |
| `densex5j152` | box jitter 15 % | b | `lmo-m18-densex5j152-001` | none | 12.8 h | 1 | `lmo-m18-densex5j152-002` |

Code at launch: commit `5973ef0`.

All 12 resumed runs finished on 2026-11-27 and their jobs are stopped (results: `TASKS.md` §9).

## How to resume

From the project root. `scripts/resume_run.sh` copies the stopped job's variant folder into the new
run folder (the old one is only read), then runs the stopped job's exact command, which continues
from the copied `last.pt`. Jobs with no saved epoch start from the beginning.

```bash
GPUS=1 CPUS=16 MEMORY=32Gi bash rcp/train.sh lmo-m18-densex5m05-002 bash scripts/resume_run.sh lmo-m18-densex5m05-001
```

Before resuming:
- The new job runs the **current** code. Check `git diff <commit> -- src scripts/m18_dense.sh
  scripts/m10_ablations.sh`: the training must not have changed (up to 2026-11-25 the only changes
  are options that are off by default).
- After the start, its `log.txt` must show `Resumed from ...: N epoch(s) done` with N as above.
- Write the new job name in the "Resumed as" column.

## Paused 2026-12-01 ~22:55 CET (user: only 1 seed of `densesymx5l` per dataset, results needed by 2026-12-08)

The 8 transfer runs of 2026-11-29 (ViT-L/512, 4×, PBR only, 2 GPUs each; `scripts/m18_dense.sh` with `DATASET`) were cut to the two seed-a `densesymx5l` runs. These six were stopped, each right after an epoch checkpoint (at most 10 min of work lost); nothing was deleted. Time left = if it runs without interruption.

| Variant | Dataset | Seed | Stopped job | Epochs saved | Time left | GPUs | Resumed as |
|---|---|---|---|---|---|---|---|
| `densesymx5l` (symmetric targets) | YCB-V | b | `ycbv-m18x4-densesymx5l2-001` | 23 | ~147 h | 2 | |
| `densesymx5l` (symmetric targets) | T-LESS | b | `tless-m18x4-densesymx5l2-001` | 16 | ~218 h | 2 | |
| `densex5l` (plain targets) | YCB-V | a | `ycbv-m18x4-densex5l-001` | 34 | ~133 h | 2 | |
| `densex5l` (plain targets) | YCB-V | b | `ycbv-m18x4-densex5l2-001` | 31 | ~136 h | 2 | |
| `densex5l` (plain targets) | T-LESS | a | `tless-m18x4-densex5l-001` | 13 | ~221 h | 2 | |
| `densex5l` (plain targets) | T-LESS | b | `tless-m18x4-densex5l2-001` | 12 | ~222 h | 2 | |

Resume with `GPUS=2 CPUS=16 MEMORY=96Gi bash rcp/train.sh <name>-002 bash scripts/resume_run.sh <stopped job>`. Since the launch the code changed only in `scripts/m18_dense.sh` (dataset option, `DENSE`, `GT_VAL`; training unchanged). Still running: `ycbv-m18x4-densesymx5l-001`, `tless-m18x4-densesymx5l-001`.

## Dropped (not to be resumed)

| Variant | Change | Seed | Stopped job | Epochs saved | Why |
|---|---|---|---|---|---|
| `vitl5122` | ViT-L/512 direct regression, 8× | b | `lmo-m15x8-vitl5122-001` | 18 | Dropped by the user 2026-11-27: direct regression is far behind dense ViT-L (test 0.691 at 4× against 0.732), so it cannot change the choice. Checkpoint kept in the run folder |
| `nhs1` | PnP only, symmetric XYZ targets, ViT-B/384, 4× | a | `lmo-m18x4-nhs1-001` | 73 | Stopped by the user 2026-12-25: at 2× the symmetric targets are not adopted (.910 / .716 against .912 / .721) |
| `nhs12` | PnP only, symmetric XYZ targets, ViT-B/384, 4× | b | `lmo-m18x4-nhs12-001` | 53 | Stopped by the user 2026-12-25: at 2× the symmetric targets are not adopted (.910 / .716 against .912 / .721) |
| `nhs1` | PnP only, symmetric XYZ targets, ViT-B/384, 8× | a | `lmo-m18x8-nhs1-001` | 11 | Stopped by the user 2026-12-25: at 2× the symmetric targets are not adopted (.910 / .716 against .912 / .721) |
| `nhs12` | PnP only, symmetric XYZ targets, ViT-B/384, 8× | b | `lmo-m18x8-nhs12-001` | 2 | Stopped by the user 2026-12-25: at 2× the symmetric targets are not adopted (.910 / .716 against .912 / .721) |
| `nhs1l` | PnP only, symmetric XYZ targets, ViT-L/512, 4× | a | `lmo-m18x4-nhs1l-001` | 3 | Stopped by the user 2026-12-25: at 2× the symmetric targets are not adopted (.910 / .716 against .912 / .721) |
| `nhs1l2` | PnP only, symmetric XYZ targets, ViT-L/512, 4× | b | `lmo-m18x4-nhs1l2-001` | 2 | Stopped by the user 2026-12-25: at 2× the symmetric targets are not adopted (.910 / .716 against .912 / .721) |
