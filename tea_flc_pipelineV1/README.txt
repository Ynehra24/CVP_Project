TEA FLC PIPELINE — FOUR PYTHON FILES

FILES
-----
preprocessing.py
    Loads COCO JSON, resolves image paths, loads RGB images, and converts
    COCO bounding boxes to SAM-compatible XYXY boxes.

segmentation.py
    Loads SAM3 once, runs text + positive-box segmentation, selects one
    candidate using confidence and predicted-box overlap, and optionally
    cleans small mask components.

features.py
    Extracts particle shape/area features and calculates count-, area-,
    and ambiguity-adjusted FLC estimates.

flc_pipeline.py
    Main entry point. Runs the complete dataset pipeline and writes masks,
    overlays, per-particle CSV, per-image CSV, and a dataset JSON summary.

IMPORTANT: DO YOU NEED THE EARLIER SCRIPTS?
-------------------------------------------
No. These four files replace the earlier one-off scripts:
    new_pipeline.py
    ABtest_pipeline.py
    latest_exp.py
    box_size_exp.py
    flc_estimation.py

Do not run those older scripts as part of this pipeline.

INPUT PATHS
-----------
Edit ANNOTATION_FILE and IMAGE_DIR near the top of flc_pipeline.py.
The defaults currently point to:

/Users/yatharthnehva/Downloads/tea project.v2i.coco/train/_annotations.coco.json
/Users/yatharthnehva/Downloads/tea project.v2i.coco/train

The IMAGE_DIR must contain the image files referenced by file_name in the
COCO JSON. If your images are elsewhere, change IMAGE_DIR.

RUNNING
-------
From the project folder:

    source sam3-env/bin/activate
    python -m pip install pillow numpy tqdm
    python flc_pipeline.py

The environment must already have compatible PyTorch and Transformers
installed, and Hugging Face access to facebook/sam3.

Do NOT run using:
    /Users/yatharthnehva/.pyenv/versions/3.12.0/bin/python

Run using the virtual environment:
    python flc_pipeline.py

TEST FIRST
----------
In flc_pipeline.py set:

    MAX_IMAGES = 5

Run once and inspect the outputs. Then set:

    MAX_IMAGES = None

to process all annotated images.

OUTPUTS
-------
tea_flc_pipeline_results/
    masks/
        <image_id>/<annotation_id>_<class>.png
    overlays/
        <image_id>_overlay.png
    instance_overlays/
        <image_id>_instances.png
    reports/
        particle_features.csv
        image_estimates.csv
        dataset_summary.json

SCOPE
-----
This pipeline uses the COCO bounding boxes as prompts. It processes images
that have those annotations. It does not yet detect particles in arbitrary
new images without bounding boxes; that requires adding a trained object
detector or another proposal-generation method.

FLC OUTPUTS
-----------
The summary includes:
    count_based_flc_percent
    area_based_flc_percent
    uncertainty_adjusted_count_flc_percent
    uncertainty_adjusted_area_flc_percent

The uncertainty-adjusted estimates allocate a configurable fraction of
unsure and touching examples to fine. Defaults are 50% of unsure and 0%
of touching to fine. These are tunable estimation assumptions.
