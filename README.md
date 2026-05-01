# Hybrid Object Detection Project

This project builds a hybrid object detection pipeline that combines **YOLOv8** and **Faster R-CNN** to evaluate object detection performance on the **Pascal VOC** dataset.

The main implementation lives in [hybrid_object_detection.ipynb](hybrid_object_detection.ipynb). That notebook is the heart of the project and shows the full workflow from model loading to evaluation and visualization.

## What Makes This Project Strong

- **Hybrid detection strategy**: YOLOv8 handles fast initial detection, while Faster R-CNN is used as a stronger fallback when YOLO confidence is low or detections are too sparse.
- **Two-stage decision logic**: The pipeline decides when to trigger Faster R-CNN based on confidence and detection count, which makes the system more adaptive than using one detector alone.
- **Pascal VOC evaluation**: The project reads VOC XML annotations, compares predictions with ground truth, and calculates IoU-based matching.
- **Clear model comparison**: It tracks true positives, false positives, false negatives, precision, recall, and mAP@0.5.
- **Visual reporting**: The notebook generates performance plots so the results are easy to understand.
- **Exportable results**: Final predictions and summary metrics are saved to JSON for later analysis.

## Project Workflow

1. Load the YOLOv8 and Faster R-CNN models.
2. Prepare the Pascal VOC validation subset.
3. Run hybrid object detection on each image.
4. Parse the ground truth annotations.
5. Match predictions with ground truth using IoU.
6. Compute evaluation metrics.
7. Generate graphs and save final results.

## Main Components in the Notebook

### 1. Model Setup
The notebook loads:
- `yolov8n.pt` for YOLOv8 detection
- `fasterrcnn_resnet50_fpn` for Faster R-CNN refinement

### 2. Dataset Preparation
It uses Pascal VOC images and XML annotations from the VOC validation split.

### 3. Hybrid Detection Function
The detection logic:
- runs YOLO first,
- checks confidence and detection count,
- optionally crops regions and runs Faster R-CNN,
- merges detections,
- applies class-wise NMS.

### 4. Evaluation Logic
The notebook measures:
- IoU matching
- TP / FP / FN counts
- precision
- recall
- mAP@0.5
- per-class AP

### 5. Final Visualization
The notebook creates plots for:
- precision, recall, and mAP
- detection counts
- per-class AP distribution

## Output Files

Typical outputs from the project include:
- `hybrid_detection_results.json` or similar saved evaluation summaries
- generated plots showing model performance
- notebook output cells with final metrics

## Repository Contents

- `hybrid_object_detection_clean.ipynb`: cleaned notebook version
- `final_evaluation_graphs.py`: plotting and evaluation graph support
- `fair_model_comparison.py`: model comparison utilities
- `VOC2012_train_val/` and `VOC2012_test/`: Pascal VOC data folders
- `yolov8n.pt`: YOLOv8 nano model weights

## How To Run

1. Open [hybrid_object_detection.ipynb](hybrid_object_detection.ipynb) in VS Code or Jupyter.
2. Make sure the Pascal VOC folders and annotation files are available in the paths used by the notebook.
3. Confirm that `yolov8n.pt` is in the project root.
4. Run the notebook cells from top to bottom so the models, dataset paths, detection logic, and evaluation variables are created in order.
5. Let the evaluation cell finish processing the selected validation images.
6. Review the printed metrics, generated graphs, and saved JSON output at the end of the notebook.

If you are using a virtual environment, activate it before running the notebook so the required Python packages are available.

## Short Summary

This project is mainly about building a practical **YOLOv8 + Faster R-CNN hybrid detector** and evaluating it properly on Pascal VOC. The notebook is the central file, and the rest of the project supports data handling, metrics, and final visualization.
