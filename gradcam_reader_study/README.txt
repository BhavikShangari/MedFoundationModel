JSIEC Grad-CAM reader study: one test image per class (39 classes), 5 fine-tuned models (JSIEC, 100% data).

Models (checkpoint)
  MedNomaly-H      /mnt/data3/bhavik/Dinomaly/checkpoints/finetune_enc_dec_JSIEC__1.0.pt
  MedNomaly-HD     /mnt/data3/bhavik/Dinomaly/checkpoints/finetune_enc_dec_JSIEC_all_classes_1.0.pt
  RETFound-MAE     /mnt/data3/bhavik/RETFound/output_dir/retfound_mae_JSIEC_finetune_1.0_multi/checkpoint-best.pth
  RETFound-DINOv2  /mnt/data3/bhavik/RETFound/output_dir/retfound_dinov2_JSIEC_finetune_1.0_multi/checkpoint-best.pth
  RetiZero         /mnt/data3/bhavik/RetiZero/checkpoints/finetune_JSIEC_1.0.pt

Grad-CAM (target = ground-truth class; each model uses its own eval preprocessing)
  MedNomaly-H/HD   last encoder block + last decoder block, summed (the head reads both streams;
                   decoder-only Grad-CAM as in Dinomaly/gradcam_viz.py misses the encoder half)
  RETFound-MAE     output of last ViT block, native global-avg pooling (as RETFound/gradcam.py)
  RETFound-DINOv2  input of last ViT block, native CLS pooling (CLS-token model; same as RetiZero)
  RetiZero         input of last ViT block (CLS-token model; as RetiZero/gradcam.py)

Display: all panels show the same region of the original image (the RETFound centre crop, which every
model saw), in original orientation (MedNomaly's brightness-based flip is undone). Maps are masked to the
fundus and min-max normalised per image and per model: compare WHERE each model looks, not how strong.

Case choice: per class, first file by name with the most models predicting the true class
(selected_cases.csv). .ipynb_checkpoints duplicates in the test folder are excluded (316 images).

Folders
  <Model>/heatmap/case_NN_<class>.png   heatmap only (448 px)
  <Model>/overlay/case_NN_<class>.png   heatmap over the fundus
  input/                                the matching input crops
  comparison/                           Input + all 5 models, labelled with predictions (png + pdf)
  comparison_all_cases.pdf              all 39 comparison figures
  blinded/case_NN.png                   models shown as Model A-E in random order (seed 0)
  blinded/blinding_key.csv              which model is which letter -- do not give to readers
  all_predictions.csv, selected_cases.csv, cache/ (raw CAMs + probabilities), scripts/, logs/

Re-run everything: bash scripts/run_all.sh   (figures only: dinov3 python scripts/make_figures.py)
