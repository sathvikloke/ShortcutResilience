# SHORTCUT-MED: Auditing Shortcut Reliance in Medical Foundation Models

Reproducible audit suite for measuring conditional shortcut reliance in
pretrained vision foundation models on clinical imaging tasks.

## Quick start

    git clone <repo-url>
    cd shortcut_med
    python -m venv .venv && source .venv/bin/activate
    pip install -e .
    python -m pytest

## Audit reproduction (from cached embeddings)

    # HAM10000 (4 FMs, ~5 min total from cache)
    for FM in random_vit_b16 biomedclip dinov2_hf rad_dino; do
      python scripts/smoke_run_real_ham10000.py --fm $FM --batch-size 8
      cp results/real_smoke_audit.csv results/real_smoke_audit_${FM}.csv
    done

    # NIH-CXR14 (4 FMs, ~45 min total from cache)
    for FM in random_vit_b16 biomedclip dinov2_hf rad_dino; do
      python scripts/smoke_run_real_nih_cxr14.py --fm $FM --batch-size 8
      cp results/real_smoke_audit_nih_cxr14.csv results/real_smoke_audit_nih_cxr14_${FM}.csv
    done

    # Assemble master table + significance + figures
    python scripts/04_build_master_table.py
    python scripts/08_bonferroni_significance.py
    python scripts/05_make_fig1_heatmap.py
    python scripts/06_make_fig2_scatter.py
    python scripts/07_make_fig3_chest_drain.py

## Repository structure

    shortcut_med/         core library (5,400 LOC)
      metrics/            SAS-CMI, HSIC, MI, distance correlation
      data/               HAM10000, NIH-CXR14 loaders
      models/             4 FM wrappers + streaming extractor
      experiments/        audit runner + linear probe
    scripts/              reproducibility scripts (04-09)
    results/              paper artifacts (CSVs + figures)
    cache/                cached embeddings (~445 MB)
    tests/                49 unit tests
    paper/                abstract + outline

## Key findings

After Benjamini-Hochberg correction across 56 audit cells:
- 34 of 56 cells exhibit statistically significant shortcut reliance.
- BiomedCLIP shows a chest-drain shortcut: SAS-CMI on
  pneumothorax x view_position is 6x higher than DINOv2-HF, despite
  similar AUROC (0.84 vs 0.83).
- DINOv2 (general SSL) can be safer than BiomedCLIP (medical multimodal)
  on view-position cues, despite never training on medical data.

## License

MIT. See LICENSE.

## Citation

Citation TBD pending arxiv submission.
