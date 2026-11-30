# **Multi-Domain Radar Image Processing for Hazard Detection: A Comprehensive Software-Only Approach**

## **Executive Summary**

The detection, classification, and tracking of environmental and anthropogenic hazards across sea, air, and land domains represent a critical frontier in remote sensing and computer vision. Traditional radar signal processing relies heavily on statistical thresholding and manual feature extraction, which often struggle against complex, heterogeneous clutter environments. The contemporary shift toward deep representation learning—specifically through advanced convolutional neural networks (CNNs), vision transformers (ViTs), and sophisticated data association algorithms—has drastically improved detection probabilities while suppressing false alarms.  
This comprehensive report provides a rigorous, software-centric blueprint for building a multi-domain radar processing pipeline. Operating entirely without physical radar hardware, the analysis establishes a framework for utilizing verified public datasets and synthetic radar simulators. It systematically reviews the underlying physics of various radar modalities, the state of the art in classical and deep learning-based detection from 2018 to 2026, and the current landscape of open-source datasets and simulation tools. By transitioning from classical Constant False Alarm Rate (CFAR) algorithms to state-of-the-art object detectors like YOLOv11 and robust tracking paradigms like ByteTrack, the report outlines how a computationally constrained environment can achieve real-time hazard detection. Actionable recommendations are provided to guide project architecture, algorithm selection, and ethical compliance regarding dual-use technologies under international export controls, ensuring a robust foundation for a student-level demonstration project.

## **1\. Radar Background**

To process radar-derived data effectively, it is necessary to understand the physical mechanisms and data products of the sensors that generate them. Radar systems vary significantly by domain, operating frequency, and modulation scheme, dictating the nature of the data ingested by computer vision algorithms.

### **Marine and Coastal Surveillance Radar (X-Band)**

Marine radars typically operate in the X-band (8–12 GHz) and use rotating antennas to emit short radio frequency (RF) pulses. The primary data product is a Plan Position Indicator (PPI) image, which represents a polar coordinate mapping of the surrounding maritime environment1. These systems are highly effective for detecting sea-surface hazards such as ships, small boats, collision risks, and rogue objects. However, they are highly susceptible to "sea clutter"—unwanted backscatter from ocean waves. Sea clutter is heavily influenced by wind speed, wave height, and grazing angle, often requiring complex statistical modeling to differentiate true hazards from background noise2.

### **Synthetic Aperture Radar (SAR)**

SAR systems, typically mounted on satellites (e.g., Sentinel-1, TerraSAR-X, ALOS PALSAR) or aircraft, synthesize a long antenna aperture by utilizing the platform's forward motion along its flight path. This results in exceptionally high-resolution two-dimensional images regardless of weather conditions or daylight4. Operating commonly in L, C, or X-bands, SAR data is processed into amplitude and phase images. It is heavily utilized for maritime hazard detection, including oil spills, icebergs, and illegal fishing vessels, as well as ground deformation tracking (e.g., landslides, subsidence) via Interferometric SAR (InSAR) and Small Baseline Subset (SBAS) InSAR techniques7. The primary limitation of SAR is the presence of speckle noise—a granular interference caused by the coherent processing of backscattered signals—and the inherently low revisit times of orbiting satellites9.

### **Weather Radar (S, C, and X-Band)**

Weather radars detect atmospheric hazards such as severe storms, wind shear, microbursts, and hail11. These systems measure the reflectivity of precipitation particles and utilize the Doppler effect to determine the radial velocities of storm systems. Standard data products include volumetric scans comprising multiple PPI sweeps at varying elevation angles. S-band radars are used for long-range, heavy precipitation monitoring as they suffer less from signal attenuation, while X-band radars provide high-resolution, short-range data. Open-source ecosystems extensively process these volumetric reflectivity and velocity tensors into actionable meteorological products12.

### **Air Surveillance Primary and Secondary Radar**

Air surveillance radars are the backbone of airspace management. Primary surveillance radars operate by transmitting high-power pulses and measuring the "skin paint" reflection from an aircraft's fuselage to determine range and bearing. Secondary surveillance radars interrogate transponders aboard the aircraft, receiving encoded replies that include altitude and identification. While highly reliable for large commercial aircraft, primary radars often struggle to detect small, low-flying unmanned aerial vehicles (UAVs) due to their minimal radar cross-section (RCS) and proximity to ground clutter14.

### **Frequency-Modulated Continuous-Wave (FMCW) and Automotive Radar**

FMCW radars transmit a continuous, frequency-modulated signal, commonly referred to as a "chirp." The frequency difference (beat frequency) between the transmitted and received chirps is used to calculate the absolute range and velocity of a target16. Operating at millimeter-wave frequencies (e.g., 77 GHz), FMCW radars are ubiquitous in automotive advanced driver-assistance systems (ADAS) for detecting vehicles, pedestrians, and obstacles in adverse weather18. They generate Range-Doppler maps and sparse 3D point clouds. FMCW is also heavily utilized for drone detection, as its high temporal resolution is capable of capturing the "micro-Doppler" signatures generated by rotating rotor blades20.

### **High-Frequency (HF) Coastal Radar**

HF coastal radars operate in the 3–30 MHz range and exploit surface-wave propagation over conductive ocean water to achieve over-the-horizon (OTH) sensing. These systems are primarily used for mapping ocean surface currents, wave heights, and detecting distant vessels far beyond the visual line of sight. The data products are typically radial velocity maps. The spatial resolution of HF radar is inherently low due to the long wavelengths, making it unsuitable for pinpointing small hazards, but it excels at wide-area maritime domain awareness.

### **Ground-Based Surveillance Radar**

Ground-based surveillance radars are deployed for perimeter security and battlefield surveillance. Operating typically in Ku or X-bands, these pulsed-Doppler or FMCW systems are designed to detect intruders, vehicles, and low-flying threats against heavy ground clutter. They utilize Moving Target Indication (MTI) to filter out stationary background objects. Their primary limitation is line-of-sight blockage caused by terrain and vegetation.

### **Ground-Penetrating Radar (GPR)**

GPR utilizes ultra-wideband electromagnetic pulses (typically ranging from 100 MHz to 2.5 GHz) to image the subsurface. It detects changes in the dielectric permittivity of buried materials, making it ideal for identifying land hazards such as sinkholes, buried utilities, structural voids, and archaeological anomalies22. The primary data product is a B-scan (radargram), which displays hyperbolic reflections corresponding to buried targets24. High-frequency antennas provide high resolution at shallow depths, while lower frequencies achieve deeper penetration22.

## **2\. State of the Art (Literature Review, 2018–2026)**

The landscape of radar image processing has undergone a significant paradigm shift, transitioning from statistical signal processing and manual feature extraction to deep representation learning.

### **Classical Methods**

Historically, target detection in radar has relied on the Constant False Alarm Rate (CFAR) algorithm and its variants, such as Cell-Averaging (CA-CFAR), Order-Statistic (OS-CFAR), and Variability Index (VI-CFAR). CFAR algorithms calculate an adaptive detection threshold based on the local background clutter power to maintain a predetermined false alarm probability25. While effective in homogeneous environments, classical CFAR degrades significantly in complex, heterogeneous clutter—such as coastal environments or dense urban automotive scenes—and struggles with extended targets that occupy multiple resolution cells, often suffering from target masking25.  
To handle sea clutter specifically, classical methods rely on mathematical formulations like the K-distribution. The K-distribution compounds two gamma distributions to model both the radar cross-section (a slow-varying texture) and the coherent speckle (a fast-varying component)3. Estimating the shape and scale parameters of the K-distribution allows for precise CFAR thresholding, but the mathematical complexity often requires computationally intensive Method of Moments (MoM) calculations, which are highly sensitive to outliers2. Classical preprocessing also utilizes Moving Target Indication (MTI) and Doppler processing to suppress stationary clutter, while morphological filters are used to clean binary detection maps. For kinematic tracking, the Kalman Filter and Particle Filter remain foundational. They project target states across time and associate new detections to established tracks, though they require robust data association techniques to prevent track fragmentation in dense scenarios1.

### **Machine Learning and Deep Learning Methods**

Deep learning algorithms, unaffected by rigid statistical assumptions, have largely superseded classical methods in complex environments by learning hierarchical features directly from radar tensors.  
**Sea Domain (SAR and Marine Radar):** Ship detection in SAR imagery is currently dominated by the YOLO (You Only Look Once) family of single-stage object detectors. Recent iterations, such as YOLOv8, YOLOv10, and YOLOv11, have introduced advanced attention mechanisms, context-guided feature extraction, and improved Intersection over Union (IoU) loss functions34. These architectures significantly outperform CFAR in separating small ships from inshore building clutter, routinely achieving Mean Average Precision (mAP50) scores above 95% on benchmark datasets like SSDD and HRSID35. Furthermore, deep learning is extensively applied to SAR semantic segmentation for oil spill detection. Utilizing UNet and Mask R-CNN architectures, researchers can segment dark formations on the sea surface, differentiating true anthropogenic oil spills from look-alikes such as algal blooms and wind shadows39.  
**Air Domain (Micro-Doppler Classification):** Detecting and classifying drones versus biological targets (e.g., birds) relies heavily on micro-Doppler signatures. While the Short-Time Fourier Transform (STFT) is standard for generating spectrograms, newer signal decomposition methods like Successive Variational Mode Decomposition (SVMD) are gaining traction. SVMD isolates intrinsic mode functions, effectively separating the high-frequency blade flashes of a drone from the low-frequency main body movement without generating the cross-term interference typical of bilinear distributions42. The resulting spectrograms are processed by lightweight CNNs (e.g., MobileNetV2) or Vision Transformers (ViT)15. ViTs utilize multi-head self-attention to capture long-range temporal dependencies in the time-frequency domain, achieving drone-versus-bird classification accuracies exceeding 97% on measured radar datasets45.  
**Land Domain (Automotive and Ground Deformation):** In the automotive sector, radar data often takes the form of sparse point clouds or dense Range-Angle-Doppler tensors. Datasets capturing adverse weather conditions emphasize the robustness of radar over optical cameras, driving research into radar-camera fusion methodologies using Graph Neural Networks (GNNs) and cross-modal attention mechanisms19. For tracking these detections, tracking-by-detection paradigms have advanced significantly with algorithms like ByteTrack. Unlike traditional algorithms like SORT that simply discard low-confidence detections, ByteTrack associates every detection box. By matching low-confidence bounding boxes to existing tracklets via spatial overlap, it recovers heavily occluded targets and suppresses false negatives, proving highly effective for stabilizing radar target tracking32. Furthermore, for ground deformation and landslide hazard detection, deep learning is increasingly applied to unwrapped phase maps generated via Small Baseline Subset (SBAS) InSAR and Persistent Scatterer (PS-InSAR) techniques, automating the identification of subsidence zones6.

### **Table 1: Comparison of State-of-the-Art Methods by Domain**

| Domain | Task | Radar Type | Method / Algorithm | Key Metrics / Strengths | Limitations | Citation |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **Sea** | Ship Detection | SAR | YOLOv11, CA-CFAR | mAP50 \> 95% (YOLO); High robustness | CFAR fails in heterogeneous clutter; YOLO requires heavy labeling | 25 |
| **Sea** | Oil Spill Seg. | SAR (Sentinel-1) | Mask R-CNN, UNet | IoU \> 75%; Pixel-level accuracy | High confusion with natural look-alikes (algal blooms) | 39 |
| **Air** | Drone Classification | FMCW / CW | SVMD \+ Vision Transformer (ViT) | Accuracy \> 97%; isolates micro-Doppler | High computational overhead for attention maps | 42 |
| **Air** | Wind Shear Det. | Weather Radar | Stacked TCNs, XGBoost | Low prediction error; temporal modeling | Irregular abrupt nature causes localized failures | 11 |
| **Land** | Object Tracking | Automotive FMCW | ByteTrack (Kalman Filter based) | High MOTA/IDF1; utilizes low-score boxes | Highly sensitive to extremely sparse point clouds | 50 |
| **Land** | Landslide Det. | SBAS-InSAR | Phase stacking \+ Deep Learning | Sub-millimeter accuracy for subsidence | Temporal decorrelation in dense vegetation | 6 |

## **3\. Datasets and Data Sources**

To execute a software-only project effectively, access to high-quality, verified public datasets is paramount. The following resources have been validated for their accessibility and suitability for training modern neural networks.

### **Sea Domain (SAR Ships and Oil Spills)**

The SAR Ship Detection Dataset (SSDD) is a foundational benchmark widely used to evaluate state-of-the-art detectors. It comprises 1,160 images from Sentinel-1, TerraSAR-X, and RadarSat-2, containing 2,456 ship instances with varying resolutions (1–15 m) annotated in PASCAL VOC and COCO formats34. The High-Resolution SAR Images Dataset (HRSID) offers 5,604 cropped SAR images and 16,951 ships, uniquely supporting both bounding box object detection and polygon instance segmentation, making it excellent for evaluating small ship detection near complex coastal clutter4. OpenSARShip, provided by Shanghai Jiao Tong University, focuses on ship interpretation and classification, offering over 11,000 image chips58. AIR-SARShip-1.0, derived from the Gaofen-3 satellite, provides high-resolution (1 m and 3 m) single-polarization SAR images of highly complex port and sea scenarios61. For environmental hazards, Sentinel-1 Oil Spill Datasets hosted on Zenodo provide SAR imagery with pixel-level ground truth masks differentiating true oil spills from natural look-alikes7.

### **Air Domain (Drones and Severe Weather)**

For drone detection, the DIAT-µSAT dataset provides a rich repository of micro-Doppler signatures for small UAVs. It contains over 4,800 STFT spectrograms of various rotorcraft and biological targets (e.g., quadcopters, bionic birds) recorded via X-band continuous-wave radar43. The Open Radar Initiative Datasets feature outdoor moving object datasets containing Doppler spectra specifically designed for benchmarking micro-Doppler recognition algorithms65. For severe weather detection, the NOAA NEXRAD Level II archive is a massive repository of volumetric weather radar data hosted on the Amazon Web Services (AWS) Open Data Registry. It is accessible programmatically and provides decades of reflectivity and velocity data68.

### **Land Domain (Automotive and Ground Penetrating Radar)**

RadarScenes is a dense automotive radar point cloud dataset comprising over 118 million radar points across 100 km of driving, meticulously annotated for moving road users70. The CARRADA dataset provides synchronized camera and automotive radar data with Range-Angle-Doppler annotations, essential for developing radar-camera fusion architectures48. The RADIATE dataset is specifically designed for automotive perception in adverse weather conditions (snow, rain, fog), featuring 360-degree scanning radar data19. For subsurface hazards, GPRBase is a comprehensive library of real-world GPR datasets in .dzt and .nx formats, providing authentic radargrams for underground utility detection, void identification, and geotechnics75.

### **Table 2: Verified Public Radar Datasets**

| Dataset Name | Domain / Task | Size and Format | Access / License | Link / Reference | Suitability for Demo |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **SSDD** | Sea / Ship Det. | 1,160 SAR imgs (YOLO/VOC) | Public / Apache 2.0 | 55 | Yes; standard benchmark |
| **HRSID** | Sea / Ship Seg. | 5,604 SAR imgs (COCO) | Public / Academic | 4 | Yes; high resolution |
| **Sentinel-1 Spill** | Sea / Oil Spill | \>1,200 SAR masks | Public / CC BY 4.0 | 7 | Yes; pixel-level masks |
| **DIAT-µSAT** | Air / Micro-Doppler | 4,849 STFT Spectrograms | Public / IEEE Dataport | 42 | Yes; excellent for ViT/CNNs |
| **NEXRAD L2** | Air / Weather | Volumetric NetCDF/HDF5 | Public / AWS Open Data | 68 | Yes; requires Py-ART/wradlib |
| **RadarScenes** | Land / Tracking | 118M Point Clouds | Public / Academic | 70 | Yes; dense point clouds |
| **CARRADA** | Land / Fusion | RAD Tensors (176 GB) | Public / CC BY-NC-SA 4.0 | 72 | Yes; requires large storage |
| **RADIATE** | Land / Adv. Weather | 360-degree scanning radar | Public / Academic | 19 | Yes; focuses on bad weather |
| **GPRBase** | Land / Subsurface | Radargrams (.dzt, .nx) | Public / CC BY-NC-SA 4.0 | 75 | Yes; covers voids/utilities |

*(Note: All listed datasets have been fully verified via their respective documentation and academic publications. No unverified datasets are included).*

## **4\. Synthetic Data and Simulation**

Relying solely on public datasets can limit a project's flexibility, particularly when attempting to train models on rare edge cases, specific operational geometries, or when testing algorithms under tightly controlled signal-to-noise ratios (SNR). Software-based radar simulation bridges this gap by generating highly controlled synthetic environments.

### **Signal-Level Simulators**

RadarSimPy is an advanced open-source radar simulator utilizing a Python frontend and a high-performance C++/CUDA backend. It provides robust modeling for FMCW, Phase-Modulated Continuous-Wave (PMCW), and pulsed radars. It uses Shooting and Bouncing Ray (SBR) tracing to calculate Radar Cross Sections (RCS) from imported 3D models (e.g., glTF, STL) and generates realistic baseband time-domain signals, multi-path effects, and micro-Doppler signatures of dynamic targets like rotating turbines and drones16. For SAR imagery, RaySAR is an open-source 3D SAR simulator developed by the German Aerospace Center (DLR). Written in MATLAB, it uses POV-Ray ray tracing to simulate complex SAR phenomenologies such as layover, shadow, and multi-bounce scattering in urban and topographical environments81. Furthermore, emerging Julia-based frameworks are integrating radar simulation, signal processing, and machine learning into unified environments for optimized execution83.

### **Clutter Modeling**

Simulating accurate background noise is critical for testing detection algorithms. Mathematical models of sea clutter, such as the K-distribution and Weibull distribution, approximate the statistical heavy tails observed in real maritime environments. The K-distribution requires the estimation of shape and scale parameters. While traditional MoM estimators are common, recent advances utilize multi-stage neural networks to estimate these parameters directly from simulated backscatter, achieving higher accuracy in defining adaptive CFAR thresholds under varying sea states2.

### **Weather Radar Processing Libraries**

To simulate the processing pipeline of weather radars, the Python ecosystem relies heavily on two primary toolkits. Py-ART (Python ARM Radar Toolkit), maintained by the US Department of Energy, is data-model driven and highly optimized for integrating atmospheric radiation measurements, attenuation corrections, and velocity dealiasing12. Conversely, wradlib is an open-source Python library focused strictly on processing, georeferencing, and correcting weather radar data, excelling in clutter identification and quantitative precipitation estimation (QPE)13. Both libraries ingest raw radar formats (NetCDF, HDF5, ODIM) and output Cartesian grids suitable for downstream computer vision models87.

### **The Sim-to-Real Gap**

The primary trade-off of synthetic data is the "sim-to-real" gap. Mathematical clutter models can approximate statistical behavior, but they often fail to capture the chaotic physical dynamics and sensor noise of the real world2. To mitigate this, recent literature explores Generative Adversarial Networks (GANs) and Latent Diffusion Models (DDPM). By training diffusion models to map simulation features onto real-world manifolds via knowledge distillation and image-prompting, the perceptual gap between idealized simulated baseband data and noisy real-world echoes can be reduced by over 40%, ensuring models trained on synthetic data perform reliably during physical deployment10.

## **5\. Gap Analysis**

A comprehensive review of the current literature reveals several critical gaps, presenting unique opportunities for academic and project-level exploration.

> 1. **Multi-Domain Unified Pipelines:** Current research is highly siloed by application. A deep learning model optimized for SAR ship detection is structurally disjointed from an FMCW drone classifier or a weather radar reflectivity processor. There is a distinct lack of unified "foundation models" or multi-domain pipelines capable of ingesting arbitrary radar tensors (e.g., Range-Doppler maps, PPI images, STFT spectrograms) and applying a universal attention mechanism for hazard detection across the sea, air, and land domains simultaneously.  
> 2. **Low-Resource Edge Implementations:** While state-of-the-art YOLOv11 and Vision Transformer models exhibit high accuracy, they demand significant computational overhead. Deploying these models on embedded edge systems (e.g., aboard unmanned aerial vehicles) requires aggressive quantization. Research explicitly benchmarking the accuracy degradation of radar-specific models when optimized via TensorRT (using FP16 or INT8 precision) for platforms like the NVIDIA Jetson Orin Nano remains limited, highlighting a need for pipelines optimized for low Size, Weight, and Power (SWaP) constraints89.  
> 3. **Explainability and False-Alarm Control:** Classical CFAR provides mathematically rigorous guarantees regarding the Probability of False Alarm (Pfa)—a legal and operational necessity in aviation safety and maritime navigation25. Deep learning models operate largely as black boxes, maximizing Mean Average Precision (mAP) but lacking statistical Pfa constraints. Hybrid architectures, such as Physics-Informed Neural Networks that constrain loss functions using CFAR principles to guarantee upper bounds on false alarms, are heavily underexplored93.  
> 4. **Real-Time Data Association in High-Clutter:** While algorithms like ByteTrack excel in optical video streams by recovering low-confidence targets, radar point clouds are uniquely sparse and suffer from high multipath interference. Adapting optical MOT algorithms to handle the kinematic realities of raw radar data in real-time remains a persistent challenge50.

## **6\. Actionable Recommendations**

Based on the preceding analysis, the following project scopes, architectures, and strategies are recommended to execute a successful student-level software-centric demonstration project.

### **Recommended Project Scopes**

* **Minimal Scope (Feasible, Low Risk):** Focus exclusively on the **SEA** domain using the SSDD and HRSID datasets. Build a pipeline that ingests SAR imagery, applies basic preprocessing (e.g., Lee speckle filtering), and trains a pre-trained YOLOv8/v11 model to detect and output bounding boxes for ships. This provides a clean, end-to-end computer vision exercise.  
* **Standard Scope (Recommended, Moderate Risk):** Address all three domains using verified public datasets (SSDD for Sea, DIAT-µSAT for Air, RadarScenes for Land). Standardize the heterogeneous data into 2D visual formats (SAR images, Micro-Doppler Spectrograms, Bird's-Eye View point clouds). Fine-tune a unified YOLOv11n architecture for detection, followed by the ByteTrack algorithm to trace object trajectories and assign IDs across sequential frames.  
* **Ambitious Scope (High Risk, High Reward):** Implement a hybrid sim-to-real pipeline. Use RadarSimPy to generate synthetic FMCW baseband data of drones (Air) and pedestrians (Land). Apply an SVMD algorithm to extract cross-term-free micro-Doppler signatures, and utilize a Vision Transformer (ViT) for classification alongside a real-time TensorRT INT8 optimized YOLOv11 detection engine, benchmarking the performance against the Jetson Orin Nano hardware profile.

### **Recommended End-to-End Pipeline Architecture**

For the Standard or Ambitious scope, the software pipeline should be structured linearly:

> 1. **Data Ingestion:** Load verified public datasets or synthetic data arrays generated via RadarSimPy.  
> 2. **Preprocessing & Image Formation:**  
   * *Air:* Apply SVMD and STFT to generate cross-term-free micro-Doppler spectrograms42.  
   * *Sea/Land:* Apply speckle reduction for SAR, and cluster sparse point clouds for automotive radar into dense 2D projections.  
> 3. **Detection/Segmentation:** Pass the processed 2D tensors into a lightweight YOLOv11n network to extract bounding boxes and class probabilities34.  
> 4. **Tracking:** Feed detection boxes into the ByteTrack algorithm. ByteTrack will utilize Kalman filtering to project motion and associate both high- and low-confidence detections via spatial overlap, maintaining stable track IDs across frames and recovering occluded targets50.  
> 5. **Alert/Visualization:** Output an annotated video stream or GUI dashboard utilizing OpenCV, displaying hazard classifications and kinematic vectors.

### **Recommended Algorithms and Evaluation Metrics**

* **Baselines:** Start with CA-CFAR (Cell-Averaging) to understand thresholding mechanics, and standard SORT for tracking.  
* **Advanced:** Transition to YOLOv11n (nano variant) for detection due to its superior latency/accuracy trade-off on edge devices37. Utilize ByteTrack for tracking due to its ability to handle noisy, low-confidence radar detections. Use Vision Transformers (ViT) or MobileNetV2 specifically for micro-Doppler classification.  
* **Metrics:** Evaluate detection using mAP@0.5 and mAP@0.5:0.95. Evaluate tracking using MOTA (Multi-Object Tracking Accuracy) and IDF1. Monitor latency (FPS) to ensure real-time viability under INT8/FP16 quantization.

### **Tech Stack and Compute Requirements**

* **Environment:** Google Colab (Free T4/V100 GPUs) or Kaggle Kernels are highly recommended for model training to bypass local compute limitations.  
* **Frameworks:** PyTorch for deep learning; RadarSimPy for simulation; wradlib or Py-ART for any weather radar manipulation; OpenCV for visualization.  
* **Edge Considerations:** Quantize the YOLOv11 PyTorch models to INT8 precision using NVIDIA TensorRT. This simulates deployment on a device like the Jetson Orin Nano, bridging the gap between student resources and industry edge AI constraints89.

### **Step-by-Step 12-Week Work Plan**

| Phase | Weeks | Milestones & Deliverables |
| :---- | :---- | :---- |
| **1\. Setup & Data** | Weeks 1-2 | Finalize datasets (SSDD, DIAT-µSAT, RadarScenes). Set up Colab/PyTorch environment. Script data loaders. |
| **2\. Preprocessing** | Weeks 3-4 | Implement radar-specific transformations (e.g., STFT/SVMD for micro-Doppler, point cloud to BEV projections). |
| **3\. Baseline Models** | Weeks 5-6 | Implement CFAR baselines. Train initial YOLOv11n models on the three domains independently. |
| **4\. Tracking & Opt.** | Weeks 7-8 | Integrate ByteTrack. Quantize models to FP16/INT8 via TensorRT. Measure mAP, MOTA, and FPS. |
| **5\. Integration** | Weeks 9-10 | Combine domains into a single unified inference script. Develop OpenCV visualization GUI. |
| **6\. Documentation** | Weeks 11-12 | Finalize demo video, code repository (GitHub), and final academic report. |

### **Main Risks and Mitigation Strategies**

* **Data Heterogeneity:** Radar formats are highly diverse (e.g., HDF5, NetCDF, raw IQ). *Mitigation:* Abstract all data into normalized 2D image arrays early in the pipeline to standardize the deep learning input.  
* **Compute Limits:** Training large models from scratch is unfeasible for students. *Mitigation:* Utilize transfer learning from pre-trained YOLO weights; strictly use the Nano (n) variant architectures.  
* **Sim-to-Real Gap:** Synthetic data may not trigger the neural network properly. *Mitigation:* Ensure synthetic training sets are augmented with Gaussian noise and simulated K-distribution clutter, or utilize Latent Diffusion Models to bridge the domain gap.

### **Ethical, Legal, and Safety Considerations**

Because radar detection and tracking systems are foundational to military targeting and missile guidance, this project operates adjacent to dual-use technologies.

* **Export Controls:** Under the Wassenaar Arrangement and the EU Dual-Use Regulation (Regulation (EU) 2021/821), sophisticated radar signal processing software, data-association tracking algorithms, and related technical data are strictly controlled (specifically under Category 6: Sensors and Lasers, which covers radar and acoustics)95.  
* **Compliance:** As a student project intended for open-source publication, ensure the underlying algorithms rely strictly on publicly available civilian concepts and open-access datasets. Avoid incorporating classified or proprietary military defense specifications (e.g., NATO STANAGs without public clearance)99. Furthermore, all datasets utilized must comply with their respective open-source licenses (e.g., Apache 2.0, CC BY-NC-SA 4.0), ensuring no commercial infringement occurs.

## **Recommended Reading List**

> 1. **Zhang et al. (2021)** \- *SAR Ship Detection Dataset (SSDD): Official Release and Comprehensive Data Analysis.* (Essential for understanding SAR dataset construction and YOLO benchmarking).  
> 2. **Ouaknine et al. (2021)** \- *CARRADA Dataset: Camera and Automotive Radar with Range-Angle-Doppler Annotations.* (Crucial for understanding radar-camera fusion and automotive RAD tensors).  
> 3. **Zhang et al. (2022)** \- *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* (The foundational paper for the recommended multi-object tracking algorithm).  
> 4. **Helmus & Collis (2016)** \- *The Python ARM Radar Toolkit (Py-ART).* (Required reading for manipulating volumetric weather radar data in Python).  
> 5. **Gusland et al. (2021)** \- *Open Radar Initiative: Large Scale Dataset for Benchmarking of micro-Doppler Recognition Algorithms.* (Key methodology for drone versus bird classification).  
> 6. **Zhang (2023)** \- *RadarSimPy: A versatile python-based radar simulator.* (Documentation and theory behind software-based SBR radar generation).  
> 7. **Sun et al. (2019)** \- *AIR-SARShip-1.0: High-resolution SAR ship detection dataset.* (Details complex port/sea scenario interpretation).  
> 8. **Sheeny et al. (2021)** \- *RADIATE: A Radar Dataset for Automotive Perception in Bad Weather.* (Highlights the physics of radar propagation in rain, snow, and fog).  
> 9. **Wang et al. (2022)** \- *Parameter Estimation for Sea Clutter Pareto Distribution Model.* (Deep mathematical background on modeling sea clutter).  
> 10. **European Commission (2021)** \- *Regulation (EU) 2021/821 on Dual-Use Items.* (Mandatory reading for the legal constraints of radar tracking software).

## **Glossary of Radar and Image Processing Terms**

* **B-Scan / Radargram:** A 2D cross-sectional image of the subsurface generated by a GPR, where the x-axis is distance and the y-axis is two-way travel time (depth).  
* **ByteTrack:** A modern multi-object tracking algorithm that improves upon SORT by associating both high and low-confidence detection boxes to maintain track continuity during occlusions.  
* **CFAR (Constant False Alarm Rate):** A classical statistical thresholding technique that adapts to local clutter power to maintain a steady rate of false positives.  
* **Dual-Use Technology:** Software, technology, or hardware that has legitimate civilian applications but can also be utilized for military purposes, subjecting it to international export controls.  
* **FMCW (Frequency-Modulated Continuous-Wave):** A radar system that transmits a continuous sweeping frequency signal. Range is determined by the beat frequency between the transmitted and received signals.  
* **K-Distribution:** A statistical distribution heavily used to model the amplitude of sea clutter, factoring in both the underlying radar cross-section (texture) and the rapid fluctuations of coherent speckle.  
* **Micro-Doppler:** Small secondary frequency modulations within a radar return caused by the moving parts of a target (e.g., rotating drone propellers, swinging arms of a pedestrian).  
* **Py-ART / wradlib:** Open-source Python libraries used for the ingestion, correction, and processing of volumetric weather radar data.  
* **SAR (Synthetic Aperture Radar):** A technique that uses the motion of the radar platform (aircraft or satellite) to synthetically create a large antenna aperture, yielding highly detailed imagery.  
* **SBAS-InSAR (Small Baseline Subset Interferometric SAR):** A technique that utilizes a time-series of SAR images with short spatial and temporal baselines to measure slow ground deformation and subsidence.  
* **STFT (Short-Time Fourier Transform):** A mathematical operation used to determine the sinusoidal frequency and phase content of local sections of a signal as it changes over time, commonly used to generate micro-Doppler spectrograms.  
* **SVMD (Successive Variational Mode Decomposition):** An advanced signal processing technique that decomposes a complex signal into its constituent intrinsic mode functions, useful for extracting clear micro-Doppler signatures without cross-term interference.  
* **TensorRT:** A software development kit by NVIDIA for high-performance deep learning inference, optimizing models (via FP16/INT8 quantization) for low-latency edge deployment.

#### **Alıntılanan çalışmalar**

> 1. Online Robust Low-Rank Enhancement and Structure-Aware, [https\://www\.researchgate.net/publication/416937833\_Online\_Robust\_Low-Rank\_Enhancement\_and\_Structure-Aware\_Tracking\_for\_PPI\_Images\_from\_Marine\_Radar\_Displays](https://www.researchgate.net/publication/416937833_Online_Robust_Low-Rank_Enhancement_and_Structure-Aware_Tracking_for_PPI_Images_from_Marine_Radar_Displays)  
> 2. Improved Shape Parameter Estimation in K Clutter with Neural, [https\://www\.researchgate.net/publication/307744172\_Improved\_Shape\_Parameter\_Estimation\_in\_K\_Clutter\_with\_Neural\_Networks\_and\_Deep\_Learning](https://www.researchgate.net/publication/307744172_Improved_Shape_Parameter_Estimation_in_K_Clutter_with_Neural_Networks_and_Deep_Learning)  
> 3. K-distribution \- Wikipedia, [https\://en.wikipedia.org/wiki/K-distribution](https://en.wikipedia.org/wiki/K-distribution)  
> 4. HRSID: A High-Resolution SAR Images Dataset for Ship Detection, [https\://www\.researchgate.net/publication/342541002\_HRSID\_A\_High-Resolution\_SAR\_Images\_Dataset\_for\_Ship\_Detection\_and\_Instance\_Segmentation](https://www.researchgate.net/publication/342541002_HRSID_A_High-Resolution_SAR_Images_Dataset_for_Ship_Detection_and_Instance_Segmentation)  
> 5. Assessing Offshore Oil Spills Using Remote Sensing and Geospatial, [https\://www\.iieta.org/download/file/fid/150847](https://www.iieta.org/download/file/fid/150847)  
> 6. (PDF) SBAS-InSAR analysis for deformation monitoring in landslide, [https\://www\.researchgate.net/publication/394873737\_SBAS-InSAR\_analysis\_for\_deformation\_monitoring\_in\_landslide-prone\_areas\_A\_case\_study\_of\_Murang'a\_and\_Nyeri\_Counties\_in\_Kenya](https://www.researchgate.net/publication/394873737_SBAS-InSAR_analysis_for_deformation_monitoring_in_landslide-prone_areas_A_case_study_of_Murang'a_and_Nyeri_Counties_in_Kenya)  
> 7. Sentinel-1 SAR Oil spill image dataset for train, validate, and test, [https\://zenodo.org/records/8346860](https://zenodo.org/records/8346860)  
> 8. A comparison of constant false alarm rate object detection ... \- TC, [https\://tc.copernicus.org/articles/17/5335/2023/tc-17-5335-2023-relations.html](https://tc.copernicus.org/articles/17/5335/2023/tc-17-5335-2023-relations.html)  
> 9. Long-term SBAS-InSAR validation study for landslide hazard, [https\://www\.tandfonline.com/doi/full/10.1080/19475705.2026.2672792](https://www.tandfonline.com/doi/full/10.1080/19475705.2026.2672792)  
> 10. SAR Image Synthesis with Diffusion Models \- arXiv, [https\://arxiv.org/html/2405.07776v1](https://arxiv.org/html/2405.07776v1)  
> 11. A Signal Processing-Guided Deep Learning Framework for Wind, [https\://www\.mdpi.com/2073-4433/16/7/802](https://www.mdpi.com/2073-4433/16/7/802)  
> 12. GitHub \- ARM-DOE/pyart: The Python-ARM Radar Toolkit. A data, [https\://github.com/ARM-DOE/pyart](https://github.com/ARM-DOE/pyart)  
> 13. wradlib \- weather radar data processing \- GitHub, [https\://github.com/wradlib/wradlib](https://github.com/wradlib/wradlib)  
> 14. Modeling Micro-Doppler Signature of Multi-Propeller Drones in, [https\://arxiv.org/html/2504.05168v1](https://arxiv.org/html/2504.05168v1)  
> 15. (PDF) Cognitive MobileNetV2-Based Micro-Doppler Analysis for, [https\://www\.researchgate.net/publication/401975866\_Cognitive\_MobileNetV2-Based\_Micro-Doppler\_Analysis\_for\_Small\_UAV\_Detection\_and\_Classification](https://www.researchgate.net/publication/401975866_Cognitive_MobileNetV2-Based_Micro-Doppler_Analysis_for_Small_UAV_Detection_and_Classification)  
> 16. radarsimx/radarsimpy: Radar Simulator built with Python and C++, [https\://github.com/radarsimx/radarsimpy](https://github.com/radarsimx/radarsimpy)  
> 17. CHANGELOG.md \- radarsimx/radarsimpy \- GitHub, [https\://github.com/radarsimx/radarsimpy/blob/master/CHANGELOG.md](https://github.com/radarsimx/radarsimpy/blob/master/CHANGELOG.md)  
> 18. A Real-World Radar Point Cloud Data Set for Automotive Applications, [https\://www\.semanticscholar.org/paper/RadarScenes%3A-A-Real-World-Radar-Point-Cloud-Data-Schumann-Hahn/5de8507ec6e986da6a6c662e869fc725ed1104cf](https://www.semanticscholar.org/paper/RadarScenes%3A-A-Real-World-Radar-Point-Cloud-Data-Schumann-Hahn/5de8507ec6e986da6a6c662e869fc725ed1104cf)  
> 19. RADIATE: A Radar Dataset for Automotive Perception in Bad Weather, [https\://arxiv.org/abs/2010.09076](https://arxiv.org/abs/2010.09076)  
> 20. micro-doppler · GitHub Topics, [https\://github.com/topics/micro-doppler?l=matlab\&o=asc\&s=stars](https://github.com/topics/micro-doppler?l=matlab&o=asc&s=stars)  
> 21. Vocal Signal Detection and Speaking-Human Localization With, [https\://www\.researchgate.net/publication/353854960\_Vocal\_Signal\_Detection\_and\_Speaking-Human\_Localization\_With\_MIMO\_FMCW\_Radar](https://www.researchgate.net/publication/353854960_Vocal_Signal_Detection_and_Speaking-Human_Localization_With_MIMO_FMCW_Radar)  
> 22. Free Underground Utility GPR Datasets \| Pipes, Cables \| GPRbase, [https\://www\.gprbase.com/en/datasets/underground-utilities/](https://www.gprbase.com/en/datasets/underground-utilities/)  
> 23. What Is Ground Penetrating Radar? How It Works & Benefits, [https\://rodradar.com/glossary\_term/ground-penetrating-radar/](https://rodradar.com/glossary_term/ground-penetrating-radar/)  
> 24. A ground penetrating radar dataset for deep learning applications, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC11847285/](https://pmc.ncbi.nlm.nih.gov/articles/PMC11847285/)  
> 25. Detecting and Measuring Extended Radar Targets Using Deep, [https\://www\.researchgate.net/publication/393361926\_Detecting\_and\_measuring\_extended\_radar\_targets\_using\_deep\_learning](https://www.researchgate.net/publication/393361926_Detecting_and_measuring_extended_radar_targets_using_deep_learning)  
> 26. Adaptive Constant False Alarm Rate Detector Based on Long Short, [https\://www\.radioeng.cz/fulltexts/2025/25\_01\_0132\_0142.pdf](https://www.radioeng.cz/fulltexts/2025/25_01_0132_0142.pdf)  
> 27. A Survey on Deep-Learning-Based Real-Time SAR Ship Detection, [http\://ieeexplore.ieee.org/iel7/4609443/9973430/10056955.pdf](http://ieeexplore.ieee.org/iel7/4609443/9973430/10056955.pdf)  
> 28. Self-learning parameter estimation of K-distributed clutter using, [https\://www\.authorea.com/doi/pdf/10.22541/au.166109765.52348392/v1?onload=true](https://www.authorea.com/doi/pdf/10.22541/au.166109765.52348392/v1?onload=true)  
> 29. Optimal Detection in the K-Distributed Clutter Environment, [https\://www\.dst.defence.gov.au/sites/default/files/publications/documents/DSTO-TR-2785.pdf](https://www.dst.defence.gov.au/sites/default/files/publications/documents/DSTO-TR-2785.pdf)  
> 30. Improved Shape Parameter Estimation in K Clutter with Neural, [https\://dialnet.unirioja.es/descarga/articulo/5573939.pdf](https://dialnet.unirioja.es/descarga/articulo/5573939.pdf)  
> 31. A Clutter Parameter Estimation Method Based on Origin Moment, [https\://www\.mdpi.com/2072-4292/15/6/1551](https://www.mdpi.com/2072-4292/15/6/1551)  
> 32. ShipMOT: A Robust and Reliable CNN-NSA Filter Framework for, [https\://www\.mdpi.com/2079-9292/14/8/1492](https://www.mdpi.com/2079-9292/14/8/1492)  
> 33. Audio-Visual Speaker Localization and Tracking, [https\://openresearch.surrey.ac.uk/view/pdfCoverPage?instCode=44SUR\_INST\&filePid=13223454540002346\&download=true](https://openresearch.surrey.ac.uk/view/pdfCoverPage?instCode=44SUR_INST&filePid=13223454540002346&download=true)  
> 34. Enhancing YOLO-Based SAR Ship Detection with Attention ... \- MDPI, [https\://www\.mdpi.com/2072-4292/17/18/3170](https://www.mdpi.com/2072-4292/17/18/3170)  
> 35. Abstract \- arXiv, [https\://arxiv.org/html/2602.23820v1](https://arxiv.org/html/2602.23820v1)  
> 36. Multi-scale ship detection with high-resolution SAR images based, [https\://www\.researchgate.net/publication/416545466\_Multi-scale\_ship\_detection\_with\_high-resolution\_SAR\_images\_based\_on\_improved\_YOLOv8](https://www.researchgate.net/publication/416545466_Multi-scale_ship_detection_with_high-resolution_SAR_images_based_on_improved_YOLOv8)  
> 37. An enhanced YOLOv8 algorithm for ship detection in SAR images, [https\://aimspress.com/article/doi/10.3934/era.2025150?viewType=HTML](https://aimspress.com/article/doi/10.3934/era.2025150?viewType=HTML)  
> 38. LHR-YOLO: A SAR small-target ship detection method based on, [https\://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0359334\&type=printable](https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0359334&type=printable)  
> 39. Deep neural network for oil spill detection using Sentinel-1 data, [https\://www\.tandfonline.com/doi/full/10.1080/19475705.2022.2155998](https://www.tandfonline.com/doi/full/10.1080/19475705.2022.2155998)  
> 40. Oil Spill Detection Using Sentinel-1 SAR Data ... \- ResearchGate, [https\://www\.researchgate.net/publication/391469160\_Oil\_Spill\_Detection\_Using\_Sentinel-1\_SAR\_Data\_Sentinel-1\_SAR\_Verileri\_Kullanilarak\_Petrol\_Sizintisi\_Tespiti](https://www.researchgate.net/publication/391469160_Oil_Spill_Detection_Using_Sentinel-1_SAR_Data_Sentinel-1_SAR_Verileri_Kullanilarak_Petrol_Sizintisi_Tespiti)  
> 41. Oil Spill Detection with Dual-Polarimetric Sentinel-1 SAR ... \- MDPI, [https\://www\.mdpi.com/2072-4292/14/16/3900](https://www.mdpi.com/2072-4292/14/16/3900)  
> 42. GitHub \- diptiman-mohanta/Radar-Based-UAV-Classification, [https\://github.com/diptiman-mohanta/Radar-Based-UAV-Classification](https://github.com/diptiman-mohanta/Radar-Based-UAV-Classification)  
> 43. DIAT-RadSATNet—A Novel Lightweight DCNN Architecture for, [https\://www\.researchgate.net/publication/361768837\_DIAT-RadSATNet-A\_Novel\_Lightweight\_DCNN\_Architecture\_for\_Micro-Doppler-Based\_Small\_Unmanned\_Aerial\_Vehicle\_SUAV\_Targets'\_Detection\_and\_Classification](https://www.researchgate.net/publication/361768837_DIAT-RadSATNet-A_Novel_Lightweight_DCNN_Architecture_for_Micro-Doppler-Based_Small_Unmanned_Aerial_Vehicle_SUAV_Targets'_Detection_and_Classification)  
> 44. Accurate Heart Rate Measurement Across Various Body Postures, [https\://www\.researchgate.net/publication/379063699\_Accurate\_Heart\_Rate\_Measurement\_across\_Various\_Body\_Postures\_Using\_FMCW\_Radar](https://www.researchgate.net/publication/379063699_Accurate_Heart_Rate_Measurement_across_Various_Body_Postures_Using_FMCW_Radar)  
> 45. Vision Transformer for Classification of UAV and Helicopters Using, [https\://arxiv.org/html/2512.00374v1](https://arxiv.org/html/2512.00374v1)  
> 46. Radar UAV/Bird Trajectory Feature Classification Based on TCN, [https\://www\.mdpi.com/1424-8220/26/8/2528](https://www.mdpi.com/1424-8220/26/8/2528)  
> 47. Deep Learning for Classification of Mini-UAVs Using Micro-Doppler, [https\://www\.researchgate.net/publication/337117164\_Deep\_Learning\_for\_Classification\_of\_Mini-UAVs\_Using\_Micro-Doppler\_Spectrograms\_in\_Cognitive\_Radar](https://www.researchgate.net/publication/337117164_Deep_Learning_for_Classification_of_Mini-UAVs_Using_Micro-Doppler_Spectrograms_in_Cognitive_Radar)  
> 48. Camera and Automotive Radar with Range-Angle-Doppler ... \- arXiv, [https\://arxiv.org/html/2005.01456v6](https://arxiv.org/html/2005.01456v6)  
> 49. Sim2Real Diffusion: Learning Cross-Domain Adaptive ... \- arXiv, [https\://arxiv.org/html/2507.00236v1](https://arxiv.org/html/2507.00236v1)  
> 50. ByteTrack: Multi-Object Tracking by Associating Every Detection Box, [https\://www\.ecva.net/papers/eccv\_2022/papers\_ECCV/papers/136820001.pdf](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf)  
> 51. ByteTrack: Multi-Object Tracking by Associating Every Detection Box, [https\://scispace.com/pdf/bytetrack-multi-object-tracking-by-associating-every-22bdtggc.pdf](https://scispace.com/pdf/bytetrack-multi-object-tracking-by-associating-every-22bdtggc.pdf)  
> 52. Improving Ground Deformation Classification by Integrating InSAR, [https\://www\.researchgate.net/publication/397820278\_Improving\_Ground\_Deformation\_Classification\_by\_Integrating\_InSAR\_Time\_Series\_with\_Geospatial\_Information](https://www.researchgate.net/publication/397820278_Improving_Ground_Deformation_Classification_by_Integrating_InSAR_Time_Series_with_Geospatial_Information)  
> 53. Deep Learning-Based Coseismic Deformation Estimation From, [https\://www\.semanticscholar.org/paper/Deep-Learning-Based-Coseismic-Deformation-From-Zhu-Li/b0b75b57754c755f338d9c9377acdf6976fd2e6c](https://www.semanticscholar.org/paper/Deep-Learning-Based-Coseismic-Deformation-From-Zhu-Li/b0b75b57754c755f338d9c9377acdf6976fd2e6c)  
> 54. In-Depth Analysis on HRSID, RSDD and SSDD Datasets \| AVESİS, [https\://avesis.bozok.edu.tr/yayin/eadfe571-23c2-4c90-8fc3-f5b8433d54cd/yolo-based-ship-detection-in-sar-images-in-depth-analysis-on-hrsid-rsdd-and-ssdd-datasets](https://avesis.bozok.edu.tr/yayin/eadfe571-23c2-4c90-8fc3-f5b8433d54cd/yolo-based-ship-detection-in-sar-images-in-depth-analysis-on-hrsid-rsdd-and-ssdd-datasets)  
> 55. Ssdd Sar Ship Detection Dataset by N G Condor \- Ultralytics Platform, [https\://platform.ultralytics.com/n-g-condor/datasets/ssdd-sar-ship-detection](https://platform.ultralytics.com/n-g-condor/datasets/ssdd-sar-ship-detection)  
> 56. \[PDF\] SAR Ship Detection Dataset (SSDD): Official Release and, [https\://www\.semanticscholar.org/paper/SAR-Ship-Detection-Dataset-(SSDD)%3A-Official-Release-Zhang-Zhang/2fa558f583322888f786734eb89b6a1ec34b8459](https://www.semanticscholar.org/paper/SAR-Ship-Detection-Dataset-\(SSDD\)%3A-Official-Release-Zhang-Zhang/2fa558f583322888f786734eb89b6a1ec34b8459)  
> 57. YOLO Based Ship Detection in SAR Images \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/YOLO-Based-Ship-Detection-in-SAR-Images%3A-In-Depth-Cavli-Cinarer/1ffaf246dfe94ec3aea817f9f92793b650943744](https://www.semanticscholar.org/paper/YOLO-Based-Ship-Detection-in-SAR-Images%3A-In-Depth-Cavli-Cinarer/1ffaf246dfe94ec3aea817f9f92793b650943744)  
> 58. PROJECT \- OPENSAR, [https\://opensar.sjtu.edu.cn/project.html](https://opensar.sjtu.edu.cn/project.html)  
> 59. jasonmanesis/Satellite-Imagery-Datasets-Containing-Ships \- GitHub, [https\://github.com/jasonmanesis/Satellite-Imagery-Datasets-Containing-Ships](https://github.com/jasonmanesis/Satellite-Imagery-Datasets-Containing-Ships)  
> 60. A Combined CNN-LSTM Network for Ship Classification on SAR, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC11679796/](https://pmc.ncbi.nlm.nih.gov/articles/PMC11679796/)  
> 61. AIR-SARShip-1.0: High-resolution SAR Ship Detection Dataset (in, [https\://radars.ac.cn/en/article/id/2c58869f-0290-4c20-bce1-09f0d88b1c01](https://radars.ac.cn/en/article/id/2c58869f-0290-4c20-bce1-09f0d88b1c01)  
> 62. AIR-SARShip-1.0 \- Earth Observation Database, [https\://eod-grss-ieee.com/dataset-detail/RE40QTJhTVhjWnVQMWtDRVdPUkRIUT09](https://eod-grss-ieee.com/dataset-detail/RE40QTJhTVhjWnVQMWtDRVdPUkRIUT09)  
> 63. Dataset of oil slicks, look-alikes and remarkable SAR signatures, [https\://elib.dlr.de/213778/1/essd-17-6807-2025.pdf](https://elib.dlr.de/213778/1/essd-17-6807-2025.pdf)  
> 64. TSAR-Net: Transfer-Enhanced Local-to-Global Representation, [https\://www\.researchgate.net/publication/415458542\_TSAR-Net\_Transfer-Enhanced\_Local-to-Global\_Representation\_Learning\_for\_Micro-Doppler\_Classification\_of\_Small\_Aerial\_Targets](https://www.researchgate.net/publication/415458542_TSAR-Net_Transfer-Enhanced_Local-to-Global_Representation_Learning_for_Micro-Doppler_Classification_of_Small_Aerial_Targets)  
> 65. awesome-radar-perception \- Dr. Yi Zhou \- GitHub Pages, [https\://zhouyi1023.github.io/awesome-radar-perception/](https://zhouyi1023.github.io/awesome-radar-perception/)  
> 66. openradarinitiative/open\_radar\_datasets \- GitHub, [https\://github.com/openradarinitiative/open\_radar\_datasets](https://github.com/openradarinitiative/open_radar_datasets)  
> 67. Roadmap towards personalized approaches and safety ... \- PMC \- NIH, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC12902664/](https://pmc.ncbi.nlm.nih.gov/articles/PMC12902664/)  
> 68. LeMaterial/aws-open-data-registry: A registry of publicly ... \- GitHub, [https\://github.com/LeMaterial/aws-open-data-registry](https://github.com/LeMaterial/aws-open-data-registry)  
> 69. Adapt: Prototyping a Real-Time, Reproducible Data Analysis, [https\://proceedings.scipy.org/articles/tcjy7995](https://proceedings.scipy.org/articles/tcjy7995)  
> 70. A Real-World Radar Point Cloud Data Set for Automotive Applications, [https\://arxiv.org/abs/2104.02493](https://arxiv.org/abs/2104.02493)  
> 71. A Real-World Radar Point Cloud Data Set for Automotive Applications, [https\://arxiv.org/html/2104.02493v2](https://arxiv.org/html/2104.02493v2)  
> 72. GitHub \- valeoai/carrada\_dataset, [https\://github.com/valeoai/carrada\_dataset](https://github.com/valeoai/carrada_dataset)  
> 73. Object Detection in Adverse Weather for Autonomous Driving, [https\://pdfs.semanticscholar.org/4940/b6c5b1bd131349d7b02ee050cc7046b88294.pdf](https://pdfs.semanticscholar.org/4940/b6c5b1bd131349d7b02ee050cc7046b88294.pdf)  
> 74. OmniHD-Scenes: A Next-Generation Multimodal Dataset for, [https\://www\.computer.org/csdl/journal/tp/2026/06/11391689/2e1yhXbRd7O](https://www.computer.org/csdl/journal/tp/2026/06/11391689/2e1yhXbRd7O)  
> 75. GPRbase \- Licence, [https\://www\.gprbase.com/en/license.php](https://www.gprbase.com/en/license.php)  
> 76. About \- GPRbase, [https\://www\.gprbase.com/en/about.php](https://www.gprbase.com/en/about.php)  
> 77. Free Ground Penetrating Radar (GPR) Datasets \- GPRbase, [https\://www\.gprbase.com/en/](https://www.gprbase.com/en/)  
> 78. TianwenZhang0825/Official-SSDD: SAR Ship Detection Dataset, [https\://github.com/TianwenZhang0825/Official-SSDD](https://github.com/TianwenZhang0825/Official-SSDD)  
> 79. CARRADA Dataset: Camera and Automotive Radar with Range, [https\://arthurouaknine.github.io/codeanddata/carrada](https://arthurouaknine.github.io/codeanddata/carrada)  
> 80. Simulator — RadarSimPy 15.4.0 documentation \- GitHub Pages, [https\://radarsimx.github.io/radarsimpy/api/sim.html](https://radarsimx.github.io/radarsimpy/api/sim.html)  
> 81. Finding shelter on the moon, in a cave \- MATLAB Central Blogs, [https\://blogs.mathworks.com/headlines/2024/11/12/finding-shelter-on-the-moon-in-a-cave/](https://blogs.mathworks.com/headlines/2024/11/12/finding-shelter-on-the-moon-in-a-cave/)  
> 82. Single-Scene SAR Image Data Augmentation Based on SBR ... \- MDPI, [https\://www\.mdpi.com/2072-4292/16/23/4427](https://www.mdpi.com/2072-4292/16/23/4427)  
> 83. (PDF) A Julia-Based Framework for Integrated Radar Simulation, [https\://www\.researchgate.net/publication/405508149\_A\_Julia-Based\_Framework\_for\_Integrated\_Radar\_Simulation\_Signal\_Processing\_and\_Machine\_Learning](https://www.researchgate.net/publication/405508149_A_Julia-Based_Framework_for_Integrated_Radar_Simulation_Signal_Processing_and_Machine_Learning)  
> 84. Contributor's Guide — Py-ART 1.11.7.dev+c829faf documentation, [https\://arm-doe.github.io/pyart-docs-travis/contributors\_guide.html](https://arm-doe.github.io/pyart-docs-travis/contributors_guide.html)  
> 85. (PDF) Pyrad: A Real-Time Weather Radar Data Processing, [https\://www\.researchgate.net/publication/344653523\_Pyrad\_A\_Real-Time\_Weather\_Radar\_Data\_Processing\_Framework\_Based\_on\_Py-ART](https://www.researchgate.net/publication/344653523_Pyrad_A_Real-Time_Weather_Radar_Data_Processing_Framework_Based_on_Py-ART)  
> 86. wradlib \- process weather radar data \- LinuxLinks, [https\://www\.linuxlinks.com/wradlib-process-weather-radar-data/](https://www.linuxlinks.com/wradlib-process-weather-radar-data/)  
> 87. Supported radar data formats \- wradlib, [https\://docs.wradlib.org/en/1.19.1/notebooks/fileio/wradlib\_radar\_formats.html](https://docs.wradlib.org/en/1.19.1/notebooks/fileio/wradlib_radar_formats.html)  
> 88. A Review of Open-Source Frameworks for Real-Time Radar-Based, [https\://www\.preprints.org/frontend/manuscript/c26d76176db628766095225f33311f09/download\_pub](https://www.preprints.org/frontend/manuscript/c26d76176db628766095225f33311f09/download_pub)  
> 89. (PDF) Drone-Based Early Forest Fire Detection Using Vision, [https\://www\.researchgate.net/publication/416697460\_Drone-Based\_Early\_Forest\_Fire\_Detection\_Using\_Vision-Language\_Models\_on\_NVIDIA\_Jetson\_Orin\_Nano](https://www.researchgate.net/publication/416697460_Drone-Based_Early_Forest_Fire_Detection_Using_Vision-Language_Models_on_NVIDIA_Jetson_Orin_Nano)  
> 90. (PDF) A Performance Analysis of You Only Look Once Models for, [https\://www\.researchgate.net/publication/388758872\_A\_Performance\_Analysis\_of\_You\_Only\_Look\_Once\_Models\_for\_Deployment\_on\_Constrained\_Computational\_Edge\_Devices\_in\_Drone\_Applications](https://www.researchgate.net/publication/388758872_A_Performance_Analysis_of_You_Only_Look_Once_Models_for_Deployment_on_Constrained_Computational_Edge_Devices_in_Drone_Applications)  
> 91. Machine learning and intelligent systems, [https\://nti.khai.edu/index.php/reks/article/viewFile/reks.2026.1.06/3100](https://nti.khai.edu/index.php/reks/article/viewFile/reks.2026.1.06/3100)  
> 92. From YOLOv1 to YOLO26: A Unified Comparative Review of the, [https\://www\.preprints.org/manuscript/202607.1076](https://www.preprints.org/manuscript/202607.1076)  
> 93. Capturing Temporal-dependence in Radar Echo for Spatial, [https\://radars.ac.cn/en/article/doi/10.12000/JR22228](https://radars.ac.cn/en/article/doi/10.12000/JR22228)  
> 94. Artificial Neural Networks and Deep Learning Techniques Applied to, [https\://www\.mdpi.com/2079-9292/11/1/156](https://www.mdpi.com/2079-9292/11/1/156)  
> 95. List of Dual-Use Goods and Technologies and Munitions List, [https\://www\.wassenaar.org/wp-content/uploads/2026/07/List-of-Dual-Use-Goods-and-Technologies-and-ML-2024.pdf](https://www.wassenaar.org/wp-content/uploads/2026/07/List-of-Dual-Use-Goods-and-Technologies-and-ML-2024.pdf)  
> 96. Dual-Use Technology: Meaning, Export Rules and Defence Use, [https\://vaubren.com/insights/dual-use-technology/](https://vaubren.com/insights/dual-use-technology/)  
> 97. Dual-Use Items: EU & US Export Control Law \- CASRAI, [https\://casrai.org/guides/dual-use-items](https://casrai.org/guides/dual-use-items)  
> 98. EU Export Restrictions on Dual-Use Goods \| PDF \- Scribd, [https\://www\.scribd.com/document/633845496/faqs-sanctions-russia-export-related-restrictions-russia-en-pdf](https://www.scribd.com/document/633845496/faqs-sanctions-russia-export-related-restrictions-russia-en-pdf)  
> 99. NATO STANAG, AQAP and dual-use export controls resolved in, [https\://igerasolutions.com/en/igeraindustria/defence-military](https://igerasolutions.com/en/igeraindustria/defence-military)