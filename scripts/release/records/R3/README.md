# AlphaFold3 on TPU and GPU: layer captures and full confidences

Author: Lorenzo Pazienza, ORCID 0009-0006-1687-0125. Contact: lorenzo.pazienza@gmail.com.
Paper: arXiv:2611.34462 (https://arxiv.org/abs/2611.34462). This is version 1 of this record, DOI
10.5281/zenodo.R3_ZENODO_ID. It goes with version 3 of the preprint (arXiv:2611.34462v3) and with version 3 of its two
companion records. Record R1, 10.5281/zenodo.24057469 (all versions), holds the inputs with ColabFold MSAs, the targets, the
manifests, the data freeze, and the run records. Record R2, 10.5281/zenodo.24057543 (all versions), holds the predicted
structures, the summary confidences, the other full confidences, the logs, and the analysis outputs. The code is at
https://github.com/lorenzopazienza/af3-cross-platform, the repository commit tagged zenodo-v3. A copy of that commit is in
record R1.

The study is pre-registered on OSF. The project is https://osf.io/qtz3v and the main study's registration is
https://osf.io/fegsy. The addenda are those of follow-up 10 (https://osf.io/nsbgp), 11 (https://osf.io/64bpy), 13
(https://osf.io/c4kh7), 14 (https://osf.io/eafkx), 15 (https://osf.io/h9yw8), 16 (https://osf.io/hcxm7), 17
(https://osf.io/x4hry), 18 (https://osf.io/mq8fh), 19 (https://osf.io/4cbgf), 20 (https://osf.io/hjf8z), 21
(https://osf.io/ctv2d), 22 to 27 (one addendum for the six, https://osf.io/tnk2x), 28 (https://osf.io/qud2y), and 29 to
33 (one addendum for the five, https://osf.io/z6tmd). A further addendum registers the new dates of part B of follow-up
22 (https://osf.io/hsxdp).

## Terms of use of this record

**This record holds AlphaFold 3 Output, provided under and subject to the AlphaFold 3 Output Terms of Use.**

**By using this information, you agree to AlphaFold 3 Output Terms of Use found at
https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md.**

**To request access to the AlphaFold 3 model parameters, follow the process set out at
https://github.com/google-deepmind/alphafold3. You may only use these if received directly from Google. Use is
subject to terms of use available at https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md.**

Every archive of this record holds the "Legally Binding Terms of Use" text file, `LEGALLY_BINDING_TERMS_OF_USE.txt`, with this
notice, and a copy of the Terms, `OUTPUT_TERMS_OF_USE.md`. The `TERMS_OF_USE.md` that AlphaFold3 wrote in each output folder is
in record R2, with the structures of the same runs.

In short (the Terms govern, and this summary does not change them): the outputs are for non-commercial use only. They must
not be used to train or create machine learning models or related technology for biomolecular structure prediction similar
to AlphaFold 3, including via distillation. Any distribution must keep this notice. Any use must cite:

> Abramson, J. et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature* 630,
> 493-500 (2024). https://doi.org/10.1038/s41586-024-07487-w

**Licence of this record: the custom licence "AlphaFold 3 Output Terms of Use", at the address above. No Creative Commons or other
licence applies to this record.**

What counts as Output here: the Terms define it as "the structure predictions and all related information provided by AlphaFold 3,
together with any visual representations, computational predictions, descriptions, modifications, copies, or adaptations that are
substantially derived from Output", and "AlphaFold 3" as the AlphaFold 3 Code and Model Parameters. The full confidences are
AlphaFold3's own output files. The layer captures are intermediate activations of AlphaFold3's trunk, recorded while it ran with
the official parameters, so they are treated as Output too.

The files are not modified. Every file is as the run wrote it, and the build stops rather than change one. So this record has no
`REDACTIONS.tsv`.

Please also cite the paper when using these data (arXiv:2611.34462).

## What this record contains

Two sets of files from the study's runs of AlphaFold3 v3.0.4 with the official model parameters:

- the 40 layer captures of follow-up 13,
- the full confidences of follow-ups 17 to 33 that are not in record R2: 49,158 files, 95.86 GB before compression.

They are a separate record because Zenodo allows 50 GB per record, and record R2 would pass that limit with them.
**No model parameters (weights) are included.** They are available only from Google DeepMind
(https://github.com/google-deepmind/alphafold3).

| archive | sessions | files | GB before compression |
|---|---|---|---|
| `af3_fu13_captures.tar.gz` | follow-up 13, arm L (3 sessions: v5e, v6e, and L4), 10 targets, seed 1 | 40 | 6.76 |
| `af3_fu17_full_confidences.tar.gz` | follow-up 17 (`dtp`, 85 sessions): the float32 trunk at the default matmul precision, less the 20 processes of its check 5, whose full outputs are in record R2 (`af3_fu17_v6fd_full_outputs.tar.gz`) | 8,940 | 17.07 |
| `af3_fu18_full_confidences.tar.gz` | follow-up 18 (`tri`, 17 sessions): Triton attention on the H100 and the A100 | 5,400 | 10.34 |
| `af3_fu19_full_confidences.tar.gz` | follow-up 19 (`rcf`, 21 sessions): recompilation of the float32 trunk on the other 50 targets | 3,000 | 5.29 |
| `af3_fu20_full_confidences.tar.gz` | follow-up 20 (`aut`, 24 sessions): the L4 without autotuning | 3,600 | 6.89 |
| `af3_fu21_full_confidences.tar.gz` | follow-up 21 (`xvm`, 21 sessions): recompilation on new VMs | 3,600 | 6.89 |
| `af3_fu22_full_confidences.tar.gz` | follow-up 22 (`tdt`, 32 sessions): XLA's deterministic flag with Triton attention | 7,200 | 13.79 |
| `af3_fu24_full_confidences.tar.gz` | follow-up 24 (`trf`, 23 sessions): the float32 trunk at the highest matmul precision with Triton attention | 2,100 | 4.25 |
| `af3_fu25_full_confidences.tar.gz` | follow-up 25 (`rch`, 28 sessions): recompilation of the highest-precision arms on new VMs | 3,600 | 6.89 |
| `af3_fu26_full_confidences.tar.gz` | follow-up 26 (`rcc`, 54 sessions): recompilation of the CPU arm on new VMs | 648 | 1.31 |
| `af3_fu27_full_confidences.tar.gz` | follow-up 27 (`rco`, 8 sessions): recompilation of the TPU arms of follow-up 6 on new VMs | 3,600 | 6.88 |
| `af3_fu28_full_confidences.tar.gz` | follow-up 28 (`pyv`, 16 sessions): the Python patch release on the GPUs | 3,600 | 6.89 |
| `af3_fu29_full_confidences.tar.gz` | follow-up 29 (`pyh`, 10 sessions): the Python patch release with XLA attention on the H100 and the A100 | 600 | 1.60 |
| `af3_fu30_full_confidences.tar.gz` | follow-up 30 (`rcd`, 8 sessions): recompilation of the H100 float32 arm at the default matmul precision | 1,800 | 3.45 |
| `af3_fu31_full_confidences.tar.gz` | follow-up 31 (`cch`, 6 sessions): the compilation cache without the environment variable and shared between VMs | 600 | 1.60 |
| `af3_fu32_full_confidences.tar.gz` | follow-up 32 (`f32c`, 120 sessions): the float32 trunk on the Xeon CPU | 720 | 1.38 |
| `af3_fu33_full_confidences.tar.gz` | follow-up 33 (`mlf`, 35 sessions): the memory limit per chip with the float32 trunk (7D5C padded to larger buckets, 25 of its 35 processes completed) | 150 | 1.34 |

Follow-up 23 ran AlphaFold3's featurisation only, with no model, so it has no confidences.

Every archive also holds `LEGALLY_BINDING_TERMS_OF_USE.txt` and `OUTPUT_TERMS_OF_USE.md`, and has a manifest
(`<archive>.sha256`) with the SHA-256 of every file in it. `LICENCES.md` gives every third-party source, its licence, the
official page, and the licence line of each archive. `SHA256SUMS` lists every file of the record.

All files come from the 948 sessions of the data freeze
`51fa4abfdb208df0964331cbdcd12d19d04926637018d36bf472988c1ad6d759` (record R1). The freeze lists every file here with its size
and its CRC32C (`results/freeze/followups31_20261218/bucket_objects.tsv`). It also gives the SHA-256 of the 40 captures and of
the 600 full confidences of follow-up 31 (`manifest_sha256.tsv` in the same folder). For the other files, the manifests of
this record are the only published SHA-256.

### Full confidences

`*_confidences.json` files as AlphaFold3 writes them, with per-atom pLDDT, PAE, and contact probabilities: one per diffusion
sample (`seed-<s>_sample-<k>/`), and at the top level of each target a copy of the one of the top-ranked sample. The
structures, the summary confidences and the ranking scores of the same runs are in record R2 (`af3_fu17_21.tar.gz`,
`af3_fu22_28.tar.gz`, and `af3_fu29_33.tar.gz`), under the same paths.

### Layer captures

One `fu13_capture_seed-1.npz` per process, a NumPy archive written by `harness/fu13_probe.py` (its docstring gives the
definition). `single_r<RR>_d<DD>` and `pair_r<RR>_d<DD>` hold the single and the pair representation at recycle RR and depth DD
of the Pairformer stack, `pair_tokens` holds the token subset of the pair entries, and `meta` is a JSON string. bfloat16 values
are stored as their 16-bit patterns in `uint16` arrays. To read one as float32:

```
import numpy as np
z = np.load('fu13_capture_seed-1.npz')
x = (z['single_r00_d00'].astype(np.uint32) << 16).view(np.float32)
```

The analysis is `analysis/fu13.py` in the repository, and its outputs are in record R2 (`analysis_outputs.tar.gz`).

### Paths

Members are `af3/<session>/<run>/<target>/...`, as in records R1 and R2, whose READMEs explain the names. Extracting the
archives of session folders of the three records in one folder puts the files of each run together. The run records of each session are in
record R1.

### Left out

The `*_data.json` of these runs, AlphaFold3's copy of each run's input. Before these archives were built, every one of them
was compared with its frozen input, in record R1 or, for follow-up 27, in `inputs_official_pipeline.tar.gz` of record R2, and
all matched.

## Versions

- Version 1, this one, DOI 10.5281/zenodo.R3_ZENODO_ID. The record starts with version 3 of records R1 and R2. R2's
  README of version 2 listed the layer captures and the full confidences of follow-ups 17 to 21 as left out. Follow-ups 22
  to 33 are new in version 3 of the records.

## Verify

```
shasum -a 256 -c SHA256SUMS                     # the archives and their manifests (sha256sum -c on Linux)
tar xzf af3_fu13_captures.tar.gz
shasum -a 256 -c af3_fu13_captures.tar.gz.sha256   # every extracted file
```

The archives are deterministic (sorted members, fixed time and owner, gzip without a timestamp): rebuilding them
with `release.py` (record R1) from the same files gives the same SHA-256.
