# Lightweight Mamba-Based Spatial–Spectral Model for High-Compression Snapshot Spectral Compressive Imaging
Zheyu Shi, Lishun Wang, Ting Luo, Miao Cao, Yong Zhong, Xin Yuan

<hr />

> **Abstract:** Snapshot compressive spectral reconstruction aims to recover a 3D hyperspectral image (HSI) from a 2D coded measurement formed through mask modulation and spectral dispersion. Achieving higher compression ratios allows for the recovery of HSIs with increased spectral resolution, which is critical for fine-grained spectral analysis in various applications. While recent deep learning approaches have achieved impressive reconstruction performance, they often struggle to balance accuracy and computational efficiency, especially when reconstructing high spectral resolution HSIs under high compression ratios. To address these issues, we propose SCI-SSM, a lightweight Spatial–Spectral State Space Model tailored for high compression ratio HSI reconstruction. SCI-SSM captures spatial–spectral contextual dependencies with linear computational complexity, enabling accurate and efficient reconstruction under high compression ratio. The proposed model is built upon a series of Spatial–Spectral Aggregation Blocks (SSABs). Each SSAB integrates a Group-wise Hybrid Spatial Block (GHSB), which models long-range spatial dependencies via multi-directional pixel interactions, and a Bi-directional Patch Spectral Block (BPSB), which captures contextual relationships between adjacent spectral bands through bi-directional spectral scanning. To the best of our knowledge, this is the first work to demonstrate accurate reconstruction of high spectral resolution HSIs from high compression ratio (83) measurements and introduces a Mamba-based architecture to address it. Extensive experiments conducted on both simulated and real-world datasets under low and high compression ratios demonstrate that SCI-SSM consistently outperforms SOTA methods in reconstruction quality, while significantly reducing computational cost.
<hr />

## Network Architecture
![Illustration of SCI-SSM](/figures/network.png)

## Installation
Please see the [Installation Manual](docs/install.md) for EfficientSCI++ Installation. 

## Prepare  Dataset:
Download cave_1024_28 ([Baidu Disk](https://pan.baidu.com/s/1X_uXxgyO-mslnCTn4ioyNQ), code: `fo0q` | [One Drive](https://bupteducn-my.sharepoint.com/:f:/g/personal/mengziyi_bupt_edu_cn/EmNAsycFKNNNgHfV9Kib4osB7OD4OSu-Gu6Qnyy5PweG0A?e=5NrM6S)), TSA_simu_data ([Baidu Disk](https://pan.baidu.com/s/1LI9tMaSprtxT8PiAG1oETA), code: `efu8` | [One Drive](https://1drv.ms/u/s!Au_cHqZBKiu2gYFDwE-7z1fzeWCRDA?e=ofvwrD))


```shell
|--SCI-SSM
    |--28-bands
    	|-- datasets
            |--cave_1024_28
                |--scene1.mat
                |--scene2.mat
                ：  
                |--scene205.mat
            |--TSA_simu_data  
                |--mask.mat   
                |--Truth
                    |--scene01.mat
                    |--scene02.mat
                    ： 
                    |--scene10.mat
    	|-- architecture
        ：  
    |--83-bands
        |-- datasets
            |-- Train
                |--0001.npy
                |--0002.npy
                ：  
                |--0100.npy
            |-- Test
                |--001.npy
                |--002.npy
                ：
                |-005.npy 
    	|-- architecture
    	|-- scripts
        ：  
```

## Training
### 83-bands
```shell
cd SCI-SSM/83-bands/

# SCI_SSM_S
sh scripts/train_sci_ssm_s.sh

# SCI_SSM_M
sh scripts/train_sci_ssm_m.sh 

# SCI_SSM_L
sh scripts/train_sci_ssm_l.sh

```


### 28-bands
```shell
cd SCI-SSM/28-bands/

# SCI_SSM_S
sh scripts/train_sci_ssm_s.sh

# SCI_SSM_M
sh scripts/train_sci_ssm_m.sh 

# SCI_SSM_L
sh scripts/train_sci_ssm_l.sh
```

