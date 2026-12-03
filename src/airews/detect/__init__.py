"""Whole-frame object detector (fixed-camera early-warning aid).

Fine-tunes a torchvision Faster R-CNN (BSD-3 code, COCO weights) on the Halmstad
drone-detection dataset (CC0) to find drone / airplane / helicopter / bird in every
frame. Motion is only a helper elsewhere; this detector is the labeller.
Ultralytics/YOLO is excluded (AGPL-3.0, repository is public).
"""
