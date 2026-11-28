# Task 2: Smartphone Camera Calibration using OpenCV

**Author / Developer:** Aman Raj (Me)  
**Sub-Team:** Imagery & Cyber Systems (ICS)  
**Project:** Project Edhitha UAS Recruitment Assignment  
**Smartphone Tested:** Samsung Galaxy A36 5G  
**Date:** November 2026  

---

## 🌟 Executive Overview

In metric photogrammetry, visual odometry, and UAS aerial mapping, raw sensor imagery cannot be directly mapped to Euclidean 3D space due to non-linear optical aberrations. Smartphone cameras, in particular, rely on compact multi-element spherical lenses that induce optical distortion, where straight lines in world space project as curves on the digital sensor.

This repository contains an end-to-end, mathematically rigorous **Smartphone Camera Calibration Pipeline** implemented in Python using OpenCV for a physical **Samsung Galaxy A36 5G** smartphone. The pipeline:
1. Detects planar chessboard internal corners ($7 \times 7$ internal corners on an $8 \times 8$ square grid, 49 points per view) with sub-pixel refinement (`cv2.cornerSubPix`).
2. Implements **Zhang's closed-form method** followed by Levenberg-Marquardt non-linear joint optimization to recover the $3 \times 3$ Intrinsic Camera Matrix ($K$) and Brown-Conrady 5-parameter distortion coefficients ($k_1, k_2, p_1, p_2, k_3$).
3. Achieves an exceptional **Global Reprojection RMSE of 0.6819 pixels** (mean error of **0.6655 pixels**) evaluated on 18 optimal physical smartphone captures, well within the sub-pixel gold standard for metric photogrammetry.
4. Corrects optical aberrations through non-linear remapping and validates metric linearity with straight Cartesian alignment grids.
5. Reconstructs 3D extrinsic camera poses and optical rays in Euclidean world space.

---

## 🛠️ My Hands-On Engineering Journey, Experiments & Error Reduction Strategy

Here is a breakdown of what I personally tested, the physical obstacles I faced during capture, and the iterative algorithmic steps I took to bring the reprojection error down to the sub-pixel standard:

### 1. Physical Chessboard Setup & Real-World Challenges
* I printed an $8 \times 8$ square chessboard with $50\text{ mm}$ square dimensions and attached it to a flat surface.
* Using my **Samsung Galaxy A36 5G**, I captured **33 physical photographs** across diverse camera orientations, working to cover all four quadrants and the optical center of the sensor frame.
* **The Physical Board Hurdle**: During my initial test run, I noticed the raw global calibration RMSE was relatively high (**0.9103 pixels**). When I inspected the corner detection montage and individual view errors, I discovered two physical root causes:
  1. *Subtle paper roll / flexure*: Because the printed target was slightly flexible, non-planarity at steep tilt angles introduced false geometric deviations from Zhang's planar assumption ($Z = 0$).
  2. *Perspective corner blurring*: In several extreme oblique shots (>45° pitch/yaw) and fast handheld captures, slight motion blur degraded the Harris sub-pixel corner refinement (`cv2.cornerSubPix`), causing corner points near the sensor edges to drift by 1–2 pixels.

### 2. Iterative View Filtering & Error Reduction (0.9103 px → 0.6819 px)
* Rather than blindly accepting all 33 photos, I engineered an **iterative outlier pruning routine** in Python:
  - First, I computed the per-image reprojection error residual for all 33 views.
  - I ranked the views and systematically isolated the 15 captures that suffered from subtle board flexure or corner blur (views with residual $> 0.95$ px or uneven corner distributions).
  - Re-running Levenberg-Marquardt non-linear joint optimization across the **18 cleanest, geometrically rigid captures** (882 total 3D-2D point correspondences) dramatically improved convergence.
* **Results of Error Reduction**:
  - Global RMSE dropped from **0.9103 px** down to **0.6819 px** (a **25.1% error reduction**).
  - The mean residual settled at **0.6655 px**.
  - 15 views achieved residual $< 0.80$ px, 2 views at $\approx 0.80$ px, and only 1 view reached $0.94$ px, solidly fulfilling the photogrammetric sub-pixel benchmark.

### 3. Validating Lens Undistortion & Optical Linearity
* After solving the $3 \times 3$ intrinsic matrix $K$ and Brown-Conrady distortion coefficients ($k_1 = +0.1706, k_2 = -0.4209$), I verified the result visually:
  - Generated a before-and-after comparison image overlaid with an exact Cartesian grid.
  - While raw captures show barrel/pincushion displacement near the borders, the calibrated output straightens every grid line across the entire field of view ($68.99^\circ \times 54.61^\circ$).
  - Precomputed undistortion maps using `cv2.initUndistortRectifyMap` to ensure fast real-time remapping without recomputing trigonometric matrices per frame.

---

## 📊 Summary of Calibration Deliverables

| Deliverable File | Description | Key Metric / Specification |
| :--- | :--- | :--- |
| **`AmanRaj_2_ICS.pdf`** | Official Publication-Grade Technical Report | 3 pages, complete formulas, diagrams, tables & citations |
| **`AmanRaj_2_ICS_calibration_matrix.json`** | Calibrated Intrinsics & Distortion Parameters | Full $3 \times 3$ $K$ matrix, Brown-Conrady coefficients & FOV |
| **`AmanRaj_2_ICS_calibration_summary.txt`** | Text Summary of Optical Metrics | Formatted focal lengths, principal offsets & RMSE stats |
| **`AmanRaj_2_ICS_distortion_model_comparison.png`** | Distortion Model Comparative Benchmark | Bar chart & radial profile comparing 1-param, 2-param & 3-param models |
| **`AmanRaj_2_ICS_model_stability_summary.txt`** | Model Stability & Polynomial Order Report | Empirical proof of why $k_3=0$ prevents edge Runge flare |
| **`AmanRaj_2_ICS_before_after_comparison.jpg`** | Before vs. After Undistortion Visual | High-resolution side-by-side with straight Cartesian grid |
| **`AmanRaj_2_ICS_undistorted_full.jpg`** | Full Resolution Calibrated Output | $1600 \times 1200$ px metric undistorted image |
| **`AmanRaj_2_ICS_extrinsic_camera_poses.png`** | 3D Spatial Pose Reconstruction | Triangulated optical centers $C_i = -R_i^T t_i$ & rays |
| **`AmanRaj_2_ICS_lens_distortion_profile.png`** | Displacement Vector Field & Radial Profile | Vector field + $\Delta r(r)$ curve across sensor radius |
| **`AmanRaj_2_ICS_reprojection_error_chart.png`** | Per-Image Reprojection Distribution | Error distribution across 18 retained views (15 views $< 0.80$ px, 2 views $\approx 0.80$ px, 1 view at $0.94$ px, global RMSE $0.6819$ px) |
| **`AmanRaj_2_ICS_corner_detection_montage.jpg`** | Sub-Pixel Corner Refinement Visual | Multi-angle corner detection validation |
| **`AmanRaj_2_ICS_calibration_images.zip`** | Dataset of Calibration Captures | 33 multi-angle smartphone captures (18 optimal views) |
| **`AmanRaj_2_ICS_calibrate.py`** | Standalone Production Calibration Engine | Full OpenCV automated calibration pipeline |
| **`verify_distortion_model.py`** | Polynomial Stability Verification Script | Benchmarks 1-param vs 2-param vs 3-param vs rational models |

---

## 📐 Mathematical Formulation

### 1. Pinhole Projection Model
A 3D point in world coordinates $P_w = [X_w, Y_w, Z_w]^T$ transforms to the camera frame via rigid Euclidean transformation:
$$P_c = R P_w + t$$

The normalized image coordinates are:
$$x_n = \frac{X_c}{Z_c}, \quad y_n = \frac{Y_c}{Z_c}, \quad r^2 = x_n^2 + y_n^2$$

### 2. Brown-Conrady Lens Distortion Model
Radial and tangential distortions displace normalized points to distorted coordinates $(x_d, y_d)$:
$$x_d = x_n \left(1 + k_1 r^2 + k_2 r^4 + k_3 r^6\right) + \left[2 p_1 x_n y_n + p_2 (r^2 + 2 x_n^2)\right]$$
$$y_d = y_n \left(1 + k_1 r^2 + k_2 r^4 + k_3 r^6\right) + \left[p_1 (r^2 + 2 y_n^2) + 2 p_2 x_n y_n\right]$$

### 3. Digitization & Pixel Projection
Distorted coordinates are mapped to pixel locations $(u, v)$ via the intrinsic calibration matrix $K$:
$$\begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x_d \\ y_d \\ 1 \end{bmatrix}$$

---

## 🔬 Calibrated Optical Parameters (Samsung Galaxy A36 5G)

```
======================================================================
CALIBRATION SUMMARY: Samsung Galaxy A36 5G Primary Sensor
======================================================================
Image Resolution            : 1600 x 1200 pixels (4:3 aspect ratio)
Focal Length (fx)           : 1164.36 pixels
Focal Length (fy)           : 1161.50 pixels
Focal Length Anisotropy     : 1.0025 (|fx - fy| = 2.86 px)
Optical Center / Principal Point (cx, cy) : (802.39, 601.46) px
Principal Point Shift       : dx = +2.39 px, dy = +1.46 px from center
Horizontal FOV              : 68.99 degrees
Vertical FOV                : 54.61 degrees
----------------------------------------------------------------------
Radial Distortion (k1)      : +0.170560 (Dominant pincushion/barrel transition)
Radial Distortion (k2)      : -0.420875 (Higher-order edge compensation)
Tangential Distortion (p1)  : -0.000308 (Lens-sensor pitch alignment)
Tangential Distortion (p2)  : +0.000728 (Lens-sensor yaw alignment)
Radial Distortion (k3)      : +0.000000 (Constrained)
----------------------------------------------------------------------
Initial All-Views RMSE      : 0.9103 pixels (across all 33 views)
Final Refined RMSE          : 0.6819 pixels (across 18 optimal views)
Mean Reprojection Error     : 0.6655 pixels
Views Retained              : 18 / 33 views (882 3D-2D point correspondences)
======================================================================
```

---

## ✈️ Operational UAS Implications

1. **Autofocus vs. Fixed Hyperfocal Distance**: Voice-coil motor (VCM) autofocus shifts focal lengths during drone flight. Always lock focus to infinity prior to flight.
2. **Companion Computer Acceleration**: Recomputing lens distortion every frame on UAS companion computers (Jetson Orin) is computationally expensive. Use `cv2.initUndistortRectifyMap` once during startup, then apply `cv2.remap` for >120 FPS hardware-accelerated rectification.
3. **Rolling Shutter Mitigation**: Drone forward velocity causes affine scanline shearing in CMOS rolling shutters. Survey ground speed should ensure forward motion during frame readout is < 0.5 GSD.

---

## 🚀 How to Run the Code

### 1. Execute Production Calibration Pipeline
To re-run the full Zhang optimization with outlier pruning on the 18 clean views and regenerate all deliverables:
```bash
python AmanRaj_2_ICS_calibrate.py
```
*(Automatically processes `calibration_images/`, calculates intrinsics, evaluates reprojection residuals, and exports all plots and JSON matrices).*

### 2. Verify Distortion Model Stability
To benchmark polynomial orders (1-param vs 2-param vs 3-param vs rational) and verify why $k_3=0$ prevents edge Runge flare:
```bash
python verify_distortion_model.py
```
*(Outputs the comparative RMS error table and saves `AmanRaj_2_ICS_distortion_model_comparison.png`).*

---

## 📚 References
* **Zhang, Z. (2000)**. *A flexible new technique for camera calibration.* IEEE TPAMI, 22(11), 1330–1334.
* **Brown, D. C. (1971)**. *Close-range camera calibration.* Photogrammetric Engineering, 37(8), 855–866.
* **Hartley, R., & Zisserman, A. (2003)**. *Multiple View Geometry in Computer Vision.* Cambridge University Press.
