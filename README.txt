# AC-YOLOv11: Deep Learning for Ancient City Detection on the Tibetan Plateau

This repository provides partial code and sample data accompanying the manuscript:

> Xuan, et al. (2025). *AC-YOLOv11: A Deep Learning Framework for Automatic Detection of Ancient City Sites on the Northeastern Tibetan Plateau*, submitted to *Remote Sensing*.

---

## Overview
This repository demonstrates an improved YOLO-based deep learning framework (**AC-YOLOv11**) for detecting ancient walled cities from high-resolution GF-2 satellite imagery in the Qinghai Lake Basin, northeastern Tibetan Plateau.  
The model integrates a dual-path attention residual network (**AC-SENet**) and deformable feature calibration to enhance feature sensitivity under erosion, vegetation cover, and modern disturbance.

---

## Repository Structure

AC-YOLOv11-QHACD/
│
├── model/
│ ├── ac_yolov11.py # AC-YOLOv11 model structure
│ ├── ac_senet.py # AC-SENet backbone with dual-path attention
│ └── utils.py # Utility functions for model components
│
├── dataset_samples/
│ ├── GF2_sample_01.jpg
│ ├── GF2_sample_02.jpg
│ └── annotations/
│ ├── labels_sample.txt
│ └── labels_sample.json
│
├── inference_demo.py # Inference demo script
├── requirements.txt # Dependencies
└── README.md

Dataset

Qinghai Lake Ancient City Dataset (QHACD) was constructed from GF-2 imagery (0.8 m pan-sharpened resolution) covering the Qinghai Lake Basin.

This repository includes some representative samples and corresponding annotation files for demonstration.

Full dataset and trained model weights are available upon reasonable request.

Imagery courtesy of the Qinghai Provincial Remote Sensing Center
👉 https://www.qhgfrs.cn/publiccms/
