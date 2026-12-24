# Same Seed, Different Top-Ranked Sample: Cross-Platform Reproducibility of AlphaFold 3 Inference on TPUs, GPUs, and CPUs

This repository holds the code, the pre-registered analysis plan, and the release scripts of a cross-platform
reproducibility study of AlphaFold 3 inference on TPUs, GPUs, and CPUs.

## Status

The study is complete. The paper and its supplement are on arXiv as
[arXiv:2611.34462](https://arxiv.org/abs/2611.34462). The data are frozen in the final data freeze
`51fa4abfdb208df0964331cbdcd12d19d04926637018d36bf472988c1ad6d759`, made on 18 December 2026, which covers 948 sessions.

## Where things are

| Path | What |
|---|---|
| `notes/analysis_plan.md` | the pre-registered analysis plan; section 10 is its change log, one dated row for every change after registration |
| `harness/` | the harness that runs AlphaFold 3 on the frozen inputs, one fresh process per run, and records each run |
| `cloud/` | the launchers: `cloud/af3_run.sh` creates a VM, runs a plan of `harness/plans/` on it, fetches the session's results and deletes the VM |
| `af3_tpu/` | the patch that adds a TPU backend to AlphaFold 3 v3.0.4 (see `af3_tpu/README.md`) |
| `inputs/`, `targets/` | the manifests of the frozen inputs and the target lists with their selection records (the inputs themselves are in record R1) |
| `analysis/` | the analyses (see `analysis/README.md`) |
| `scripts/analysis_runs/` | one folder per analysis run, with its session list and the `reproduce.sh` that regenerates its outputs |
| `scripts/freeze/` | the data freeze and its index |
| `scripts/release/` | the Zenodo release: `release.py`, `RUNBOOK.md`, and the README, metadata and licences of each record in `records/` |
| `paper/` | the paper's tables and figures (`paper/assets/`) and `paper/NUMBERS.md`, every number in the paper with its source; the text of the paper is on arXiv |
| `analysis/paper_assets_isc.py` | the generator of the paper's tables and figures (with `paper_assets_fu678.py`, `paper_assets_fu9.py` and `paper_assets_fu10_11_12.py`) |
| `tests/` | tests of the cloud scripts against a fake `gcloud` |
| `src/` | the AlphaFold 2 benchmark scripts of the earlier study |
| `drafts/` | drafts of plan rows and launch notes, kept as written |

The plan and its addenda are registered on OSF: the main study at https://osf.io/fegsy, and the addenda of follow-ups
10 (https://osf.io/nsbgp), 11 (https://osf.io/64bpy), 13 (https://osf.io/c4kh7), 14 (https://osf.io/eafkx),
15 (https://osf.io/h9yw8), 16 (https://osf.io/hcxm7), 17 (https://osf.io/x4hry), 18 (https://osf.io/mq8fh),
19 (https://osf.io/4cbgf), 20 (https://osf.io/hjf8z), 21 (https://osf.io/ctv2d), 22 to 27 (one addendum for the six,
https://osf.io/tnk2x), 28 (https://osf.io/qud2y), and 29 to 33 (one addendum for the five, https://osf.io/z6tmd). A further
addendum registers the new dates of part B of follow-up 22 (https://osf.io/hsxdp).

## Reproducing an analysis

1. Create the environment:
   `uv venv --python 3.12 analysis/.venv && uv pip install --python analysis/.venv/bin/python -r analysis/requirements.txt`.
   The figures use a second one, `analysis/figures/.venv`, from `analysis/requirements-figures.txt`, and follow-up 1 a third
   one, `analysis/ppi/.venv`, from `analysis/requirements-ppi.txt`.
2. Download records R1 and R2 (below), and record R3 for the analyses that read the layer captures of follow-up 13 or the
   full confidences of follow-ups 17 to 33. Extract the archives of session folders (members `af3/<session>/...`) into
   `results/`, and the other archives (members `results/...`, `data/...`, `inputs/...`, `targets/...`) at the repository
   root.
3. From the repository root, run `bash scripts/analysis_runs/<name>/reproduce.sh`. Some scripts take the analysis date,
   as `DATE=YYYYMMDD bash ...`; the header of each script says so. `scripts/analysis_runs/check_byte_identity.sh` reruns
   analyses and checks that their outputs come back byte for byte.

To rebuild the paper's tables and figures, run `scripts/analysis_runs/paper_assets/reproduce_followups34.sh` and the four
generators `analysis/paper_assets_*.py` with `analysis/figures/.venv/bin/python`; they read `results/analysis/` (rerun, or
from R2's `analysis_outputs.tar.gz`) and write `results/paper_assets_*/`. Then `bash paper/build_assets.sh` copies them
into `paper/assets/`, checks every input's SHA-256 and writes the derived and relabeled tables with `paper/tools/`
(see `paper/README.md`).

## Data

- Record R1, DOI [10.5281/zenodo.24057469](https://doi.org/10.5281/zenodo.24057469) (all versions), CC BY 4.0: inputs
  with their alignments, target lists, manifests, the data freeze, session lists and run records, and a copy of this
  repository at the commit tagged `zenodo-v3`, without `paper/assets/` (in R2, under the AlphaFold 3 Output Terms).
  Version 1, DOI [10.5281/zenodo.24057470](https://doi.org/10.5281/zenodo.24057470), holds the copy at the commit tagged
  `zenodo-v1`, and version 2, DOI [10.5281/zenodo.24665482](https://doi.org/10.5281/zenodo.24665482), the copy at the
  commit tagged `zenodo-v2`. Version 3, the current one, has the DOI
  [10.5281/zenodo.25531874](https://doi.org/10.5281/zenodo.25531874).
- Record R2, DOI [10.5281/zenodo.24057543](https://doi.org/10.5281/zenodo.24057543) (all versions), under the AlphaFold 3
  Output Terms of Use: AlphaFold 3 outputs, the results of its data pipeline, and the analysis outputs derived from them.
  Version 1 has the DOI [10.5281/zenodo.24057544](https://doi.org/10.5281/zenodo.24057544), version 2 the DOI
  [10.5281/zenodo.24665587](https://doi.org/10.5281/zenodo.24665587), and version 3, the current one, the DOI
  [10.5281/zenodo.25532046](https://doi.org/10.5281/zenodo.25532046).
- Record R3, DOI [10.5281/zenodo.25530977](https://doi.org/10.5281/zenodo.25530977) (version 1), under the
  AlphaFold 3 Output Terms of Use: the 40 layer captures of follow-up 13, and the full confidences of follow-ups 17 to 33
  that are not in R2. It starts with version 3 of R1 and R2.
- The `*_data.json` files, AlphaFold 3's copy of each run's input, are in no record, except those of the 20 processes of
  follow-up 17's check 5 (in R2). R2's README says how they were checked against the frozen inputs. The analyses that compare
  every output file of two runs byte for byte also read them, and the data freeze gives the SHA-256 of every file they read. Run
  from the records alone, the `reproduce.sh` of `fu13`, `fu14`, `rcx`, `hlo`, and `rcf` lists the `*_data.json` files as
  missing and stops. Their outputs are in R2's `analysis_outputs.tar.gz`.
- The AlphaFold 3 logs in the records have their home paths redacted, so their SHA-256 differs from the one in the data
  freeze (`REDACTIONS.tsv` of each record gives both). `analysis/paper_assets_isc.py` checks these logs against the freeze and
  stops on the redacted copies. The tables and figures it writes are in R2 and in `paper/assets/`.

## Paper

The paper, *Same Seed, Different Top-Ranked Sample: Cross-Platform Reproducibility of AlphaFold 3 Inference on TPUs, GPUs,
and CPUs*, and its supplement are on arXiv as [arXiv:2611.34462](https://arxiv.org/abs/2611.34462). To cite this work, see
`CITATION.cff`.

It follows the preprint *Using the Whole Slice: AlphaFold2 Inference on an Eight-Chip TPU v5e*
([arXiv:2609.34818](https://arxiv.org/abs/2609.34818)). The code and data of that preprint are archived at
[github.com/lorenzopazienza/alphafold-tpu-benchmark](https://github.com/lorenzopazienza/alphafold-tpu-benchmark).

## Author and contact

Lorenzo Pazienza, LUISS Guido Carli University. lorenzo.pazienza@gmail.com. ORCID
[0009-0006-1687-0125](https://orcid.org/0009-0006-1687-0125).

## Licences

- Code of this repository: MIT (`LICENSE`).
- Files listed in `NOTICE`, copied from github.com/lorenzopazienza/alphafold-tpu-benchmark: MIT, Copyright (c) 2026
  Lorenzo Pazienza and Ihab El Bani (`LICENSES/MIT-alphafold-tpu-benchmark`).
- `af3_tpu/af3_tpu.patch`: the lines of AlphaFold 3's `run_alphafold.py` it carries stay under the Apache License 2.0
  (`LICENSES/Apache-2.0`).
- Tables and figures in `paper/assets/`: AlphaFold 3 Output Terms of Use,
  https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md.
- Third-party data in `targets/` and `inputs/` and in the Zenodo records: see
  [`scripts/release/records/LICENCES.md`](scripts/release/records/LICENCES.md).
- AlphaFold 3 model parameters: never included in this repository or in the Zenodo records; they are available only
  from Google DeepMind, under its own terms of use.

## Use of AI

The author conceived and directed the study, made every decision, launched every run, and validated every result. He used
Claude Code (Anthropic) to write the code and the analyses and to assist with the writing of the paper. He reviewed the
code and the analyses at every step, worked on every sentence of the paper by hand, and is fully responsible for the
content. Each number in the paper is checked, by a script or by hand, against the versioned file it cites, and
`paper/NUMBERS.md` lists each number with its source.
