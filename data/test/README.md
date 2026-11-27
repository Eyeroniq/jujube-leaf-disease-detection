# External test set (labelled, dated, geotagged)

45 jujube leaf photos for testing the trained model: 15 `anthracnose/`, 15 `powdery_mildew/`, 15 `healthy/`.
Never used for training, model selection or threshold tuning.

- **Source:** Mendeley Data, *Plum/Jujube Leaf Disease Classification Dataset*, doi:10.17632/58py9f3nsy.1, CC BY 4.0
  (https://data.mendeley.com/datasets/58py9f3nsy/1). Downloaded 2026-11-26. Original full-resolution phone photos;
  only the selected files were fetched (HTTP range requests), not the 7 GB zip.
- **Metadata:** `metadata.csv` gives, per file: label, EXIF capture date, GPS latitude/longitude, phone model,
  original filename and path inside the source zip. EXIF is also kept inside each JPEG.
- **Where/when:** Anthracnose and Powdery Mildew were taken 23 Mar 2025 at about 23.9088 N, 90.3917 E; Healthy were
  taken 18 Mar 2025 (EXIF; filenames say 19 Mar) at about 23.9576 N, 90.3716 E. Both sites are in Savar, Dhaka,
  Bangladesh. That's a single region and season.
- **Selection:** only images with both EXIF date and GPS were considered. Picks were made by eye for clear symptoms
  (white powdery patches / brown-orange necrotic lesions / fresh green leaf). About half the source's GPS-tagged
  "Healthy" images looked dark and spotty and were left out. Labels haven't been confirmed by an expert.
- **Overlap with training data:** probably the same research group as the training dataset (yxmf3cd865).
  `src/part5_external_test.py` compares every test image with every training image (pHash and model-feature cosine).
  3 pairs were flagged, and on visual review all 3 were different leaves, so no duplicates were found.

Run the test: `.venv\Scripts\python.exe -I src\part5_external_test.py` → `results/part5/`.
