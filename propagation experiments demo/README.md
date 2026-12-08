# Propagation experiments demo

Start with `01_video_demos/`: car-shadow and car-roundabout show favorable cases; breakdance, BMX and parkour show difficult motion. `02_experiment_results/` contains copies of the saved summaries, CSVs, charts and side-by-side videos, organized by experiment. `03_flow_and_ransac/` contains newly generated explanatory visuals when available.

Methods: A = SAM 3 each frame; B = SAM 3 initial mask + EdgeTAM; D = DINO matching; E = DIS flow + periodic EdgeTAM; F = KLT + RANSAC + periodic EdgeTAM; G = DIS + RANSAC + periodic EdgeTAM; H = DIS with an empty-correction guard; I = DIS + DINO feature memory. @5/@10/@20 denotes the correction interval in processed frames. C is a simulated async baseline whose timing omits inline SAM work and must not be interpreted as valid asynchronous latency.

Offline IoU processes every frame; latency and frame-skipping results come from a separate simulated real-time pass. Do not treat them as measured live IoU. Later corrector/oracle diagnostics use ground-truth initialization rather than SAM and are not directly comparable to the tracking demos. RANSAC applies one 2D transform; DIS estimates a dense field.

Existing results are preserved in realtime_tracking/outputs. The generated flow and RANSAC figures use DAVIS annotations to isolate the object; they are explanatory visualizations, not predictions or quality measurements.

## Reading the flow / RANSAC visuals

The left panel shows DIS optical-flow arrows at sampled pixels inside the annotated object. Each arrow starts in the first frame and points to DIS's predicted location in the next frame. The right panel shows sampled dense-flow correspondences: green agrees with a single 2D partial-affine transform fitted by RANSAC, red is rejected (3-pixel threshold). The number in the title is inliers / sampled correspondences. Red means disagreement with this fitted model, not necessarily incorrect optical flow. Results are based on one chosen frame pair and the human annotation, not SAM initialization or an entire-video statistic.

The feature-propagation pilot checkpoints remain on the Modal volume `davis-corrector-runs/feature-pilot-7c08347eb628`; they were not downloaded into this folder. The local 256-resolution corrector results, smoke tests, diagnostics, videos and reports are included where saved in the repo.

The collected files are hard links when supported, preserving disk space. They share content with the original files: make a separate copy before editing a collected file.
