# GrainSight

Batch analysis of polycrystalline grains in SEM TIFF images. The pipeline extends the pretrained [Cellpose](https://github.com/MouseLand/cellpose) (cpsam_v2) to ceramic SEM images by mitigating contrast, segmenting images, filtering edge and small objects, then measuring equivalent circular diameter, area, perimeter and roundness. Inspect the overlays before interpreting results. Segmentation quality depends on image contrast, grain size and acquisition conditions.

## Try the notebook
Open GrainSight.ipynb in Google Colab and run all cells in a fresh session. The default synthetic test requires no upload. Set USE_UPLOAD to True to analyze one authorized TIFF with known scale. A GPU is optional. First run needs internet access for packages and model weights. The notebook contains a snapshot of the pipeline. Update it if the script changes.

## Local batch workflow
Use Python 3.11 in a fresh virtual environment. From the repository root run:

    python -m pip install -r requirements.txt
    mkdir input_images

Put single-frame grayscale or RGB TIFFs in input_images with unique base names. Copy calibration.example.csv to calibration.csv and replace the illustrative row with one row per image. Match the full filename including extension. Enter the scale bar length in micrometers and its measured pixel length. The final column is the first annotation row (zero-based). Leave blank for no fallback crop. Automatic dark-footer detection takes priority. Check crops and overlays.

Missing calibration entries silently use the original sample defaults (5 micrometers per 504 pixels and row 860). Always supply your own calibration. Then run:

    python ybag_cellpose_full_automation.py

Inspect results/batch_summary.csv, results/csv, results/trace_overlays, results/colored_grains and the mask folders. The script skips complete outputs. Move previous results out of the working directory before repeating a run with changed settings or calibration.

## Provenance
The batch script is the original project source. Cellpose provides the pretrained segmentation model. The Colab wrapper, synthetic test and packaging documentation were prepared with AI assistance. No laboratory images or measured results are distributed.
