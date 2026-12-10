# pyeggSR
Equality Saturation for Symbolic Regression

## Reproducible studies

Scripts to compare pyeggSR with the upstream pyCGP baseline across local
segmentation datasets and the W2S microscopy denoising benchmark are in
[`study_runners/`](study_runners/README.md). The guide covers pinned baseline
checkouts, W2S preparation, paired-seed runs, and result reports.

`ceggp.py` defaults to the old function set. Use `--functions new` (or
`old_new`) to add `MedianBlur`, `GaussianBlur`, `Denoizing`, CLAHE, adaptive
thresholding, LBP/GLCM texture operators, and bilateral filtering.
`run_ceggp.sh` accepts the same choice as its sixth argument:

```bash
python ceggp.py melanoma --functions new
sh run_ceggp.sh 1 30 melanoma exact 50000 new
```

Direct `ceggp.py` runs resize training data to `0.25` for melanoma and `0.20`
for `dent*` datasets; `--train-scale` overrides these defaults. Test images
continue to use the configured test scale.

The new operators participate in the existing `--rules exact` saturation.
Only validated exact identities are installed; no unverified denoising/filter
identities are assumed.
