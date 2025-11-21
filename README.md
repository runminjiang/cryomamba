# CryoMamba

## Installation

### Requirements
- **Python**: 3.10
- **CUDA** : 11.8
- **Torch**: 2.1.0
- **Torchvision**: 0.16.0

### Steps

1. **Install CUDA 11.8** (Optional)

Download the CUDA installation package from https://developer.nvidia.com/cuda-11-8-0-download-archive, and then install it.

```bash
sh cuda_11.8.0_xxx_linux.run --silent --toolkit --override --toolkitpath=/path/to/your/cuda/dir
```

Set the CUDA-related environment variables.
```
export CUDA_HOME=/path/to/your/cuda/dir
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

2. **Create a virtual environment**  
```bash
conda create -n cryomamba python=3.10 -y
conda activate cryomamba
```

3. **Install [PyTorch](https://pytorch.org/get-started/previous-versions/#linux-and-windows-4) 2.2.0**  
```bash
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu118
```

4. **Install [Mamba](https://github.com/state-spaces/mamba)**  
```bash
pip install causal-conv1d==1.4.0
pip install https://github.com/state-spaces/mamba/releases/download/v2.1.0/mamba_ssm-2.1.0+cu118torch2.0cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# If it doesn't work
pip install https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.2.0.post2/causal_conv1d-1.2.0.post2+cu118torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install https://github.com/state-spaces/mamba/releases/download/v1.2.0.post1/mamba_ssm-1.2.0.post1+cu118torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

5. **Install CryoMamba**  
```bash
cd CryoMamba/cryomamba
pip install -e .
pip install numpy==1.26.4
```

## Quick Inference Example

1. **Download model weights and test data** 
   Get them from: [Google Drive link](https://drive.google.com/drive/folders/1M5BjwMnTwzqsNNAtQ8CBg5rE0PsvH_u5?usp=drive_link)

2. **Prepare directories** 
   Move the downloaded weights into `data/CryoMamba_results/`
	
3.	Run inference

```
nnUNetv2_predict \
    -i imagesTs \
    -o cryomamba_output \
    -d DATASET_ID \
    -c 3d_fullres \
    --disable_tta \
    -f all \
    -tr nnUNetTrainerCryoMamba
```

4.	Evaluate results

```
nnUNetv2_evaluate_folder \
    cryomamba_output \
    imagesTr \
    -djfile PATH_TO_DATASET_JSON \
    -pfile PATH_TO_PLANS_JSON
```

## Preprocessing  

CryoMamba is built on the [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) framework, so you need to prepare the dataset according to nnU-Net's requirements. You can refer to the guide here: [nnU-Net Dataset Format Guide](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md).

For example:

```
data/
├── CryoMamba_preprocessed
├── CryoMamba_raw
│   └── Dataset001_Taskxxx
│       ├── dataset.json
│       ├── imagesTr
│       ├── imagesTs  # optional
│       ├── labelsTr
│       └── labelsTs  # optional
└── CryoMamba_results
```

Then, adjust the base path in `cryomamba/nnunetv2/paths.py` as follows:

```python
# Example to set base path
base = '/root/CryoMamba/data'  # Use your nnU-Net data directory location
nnUNet_raw = join(base, 'CryoMamba_raw')
nnUNet_preprocessed = join(base, 'CryoMamba_preprocessed') 
nnUNet_results = join(base, 'CryoMamba_results') 
```

To preprocess your datasets, run:

```bash
nnUNetv2_plan_and_preprocess -d DATASET_ID --verify_dataset_integrity -np 2 -c 3d_fullres
```


## Model Training

### Train a CryoMamba model

```bash
nnUNetv2_train DATASET_ID 3d_fullres all -tr nnUNetTrainerCryoMamba
```

## Inference

### Predict samples with CryoMamba model

```bash
nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d DATASET_ID -c 3d_fullres --disable_tta -f all -tr nnUNetTrainerCryoMamba
```

------

## Evaluate

### Evaluate CryoMamba model performance

```bash
nnUNetv2_evaluate_folder GT_FOLDER PRED_FOLDER -djfile Path_Dataset_json -pfile Path_Plans_json
```

- `PRED_FOLDER`: Path of the prediction file or folder
- `GT_FOLDER`: Path of the corresponding ground truth file or folder
- `Path_Dataset_json`: Path to `dataset.json`
- `Path_Plans_json`: Path to `plans.json`
