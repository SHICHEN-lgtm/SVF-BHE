# 🏙️ SVF-BHE: Semantic-Visual Fusion for Urban Building Height Estimation

## 📖 Overview
This project proposes the **Semantic-Visual Fusion Building Height Estimation (SVF-BHE)** framework. To address the limitations of existing methods that fail to link building functions with height distribution, this model integrates **Point-of-Interest (POI)** functional semantics with multi-source **Sentinel-1** (SAR) and **Sentinel-2** (optical) imagery. By transforming discrete POI data into a spatially continuous semantic representation, the framework jointly learns semantic and visual information and performs cross-modal fusion to achieve large-scale, high-precision building height estimation.

## 📊 Study Area & Data
*   **Study Area**: Covers 22 representative cities across three major urban agglomerations in China (Beijing-Tianjin-Hebei, Yangtze River Delta, and Pearl River Delta), with a total research area of approximately 30,844.29 km².
*   **Data Sources**:
    *   **Sentinel-1**: VV/VH dual-polarization SAR imagery (10m resolution, providing structural information).
    *   **Sentinel-2**: Red, Green, Blue, and NIR band optical imagery (10m resolution, providing visual features).
    *   **POI Data**: Sourced from the Amap Open Platform, classified into 6 core categories (Commercial, Residential, Scenic Spots, Transportation Facilities, Public Services, Science & Education).
<img width="3204" height="2821" alt="研究区域-2" src="https://github.com/user-attachments/assets/5fb592c2-bda4-40b3-bbdb-7d6993acc689" />


> **Fig. 1. Spatial distribution map of 22 cities and three major urban agglomerations in the study area.**

## 🧠 Model Architecture
The model adopts an encoder-decoder structure. The core innovations are as follows:

### 1. Spatial Continuity Processing of POI
Utilizes One-hot encoding and a spatial distance weight matrix to transform discrete point-based POI data into spatially continuous semantic feature maps, overcoming the limitations of traditional kernel density estimation.

<img width="1257" height="1427" alt="POI处理" src="https://github.com/user-attachments/assets/a67e90e6-f96d-487d-8652-cb67390f44bb" />

> **Fig. 2. Flowchart of POI semantic information extraction.**

### 2. Multi-Modal Feature Extraction (MGCE & CFE)
Designs a collaborative structure combining **Mamba** and local convolutions. It uses Mamba's global receptive field to capture global context and CNN to extract local details.

<img width="3600" height="2304" alt="整体模型架构" src="https://github.com/user-attachments/assets/36a246cf-4dd6-4c7d-b9b8-19fa9d6ba7a8" />

> **Fig. 4. Overall architecture of the proposed SVF-BHE.**

<img width="903" height="535" alt="后两层编码网络" src="https://github.com/user-attachments/assets/7e8da8c4-ce35-468b-a58f-7f9017bd8f68" />

> **Fig. 5. The structure of MGCE.**

### 3. Multi-Scale Boost Module (MSBM)
Employs parallel convolutions with varying kernel sizes (\(3\times3, 5\times5, 7\times7\)) to enhance the representation of multi-scale building features.

### 4. Tri-Modal Feature Fusion Module (TMFM)
Designs Patch Cross-Modal Fusion (PCMF) and a gating mechanism to achieve adaptive weighted integration of Sentinel-1, Sentinel-2, and POI features, strengthening cross-modal feature coupling.

## 🏆 Results
*   **Overall Accuracy**: Tested on 22 cities, the model achieved an excellent performance with **\(R^2 = 0.65\)** and **RMSE = 1.82 m**.
*   **Comparisons**: The proposed model significantly outperforms mainstream baselines (SBHE, MBHR-Net, MF-BHE, AMN, U-Net++), achieving an \(R^2\) growth of 16.1%–282.4% and an RMSE decline of 9.0%–33.6%.
*   **Consistency**: The histogram comparison shows that the predicted building height distribution highly overlaps with the reference data (\(\mu=0.30\) vs \(0.36\)).


<img width="793" height="817" alt="模型整体效果" src="https://github.com/user-attachments/assets/8a22ee48-4888-47f7-a73f-ed307b940226" />

> **Fig. 7. Accuracies of building height estimation by the proposed SVF-BHE.**


<img width="1409" height="1378" alt="模型各城市指标展示-1" src="https://github.com/user-attachments/assets/904714cc-4565-47bf-a510-eeac680f7bfa" />

> **Fig. 9. Butterfly plot of \(R^2\) and RMSE for building height estimation in 22 cities based on the proposed model.**
> 
> **[Insert Image 7: Model Comparison Scatter Plot]**


<img width="4615" height="2950" alt="对比实验散点图" src="https://github.com/user-attachments/assets/092161c2-b5dd-47e9-8a30-63af1ac6ec4f" />

> **Fig. 13. Accuracy comparison between this proposed model and five comparative models.**
> 
> **[Insert Image 8: Visual Comparison]**


> **Fig. 14. Visual comparison between this proposed model and five comparative models in 8 cities.**

## 🔬 Ablation Studies
*   **Module Effectiveness**: The joint deployment of MSBM and TMFM yields the best performance, increasing \(R^2\) by 14.04% and decreasing RMSE by 12.50% compared to the baseline.
*   **Data Modality Contribution**: Removing POI, Sentinel-1, or Sentinel-2 data leads to \(R^2\) drops of 6.76%, 12.16%, and 52.70%, respectively. This proves the critical role of POI semantic information in distinguishing building/non-building areas and the necessity of multi-modal fusion.

## 🛠️ Tech Stack
*   **Language**: Python
*   **Deep Learning Framework**: PyTorch
*   **Key Libraries**: Mamba, OpenCV, GDAL, NumPy, Pandas
*   **Data Processing Platform**: Google Earth Engine (GEE) (for multi-source remote sensing data preprocessing)
