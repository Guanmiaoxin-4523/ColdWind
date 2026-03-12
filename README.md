# LoViF 2026 Real-World All-in-One Image Restoration Challenge
Team name:ColdWind

## Setup
1) Create a conda environment and activate it.
```
conda create -n unirestore python=3.11 -y
conda activatre unirestore
```
2) Clone and enter into repo directory.
```
git clone https://github.com/Guanmiaoxin-4523/ColdWind.git
cd UniRestore
```
3) Install remaining dependencies
```
pip install -r requirements.txt
```
4) Download pretrained UniRestore checkpoints and place them into path (./UniRestore/logs/).
- [Stage1 checkpoint](https://drive.google.com/file/d/1ypRMjmjfgZn75Y5ZVasm_oDS3tBjtGmp/view?usp=sharing)
- [Stage2 checkpoint](https://drive.google.com/file/d/1dyJgnCiSBRTfD68x_YkMQKSenpPwv0Ho/view?usp=sharing)


## Prepare Dataset
We use a JSON file to collect all the degraded images, ground truth images, and the corresponding annotations.
Each entry in the JSON contains a row formatted as:
"path_to_lq path_to_hq annotation".
Please download the dataset into the corresponding task folder, and then use the following command to create the data list:
```
python make_ir_lists.py /
--dataset-root ./UniRestore/LoViF/dataset /
--out-dir ./dataset/PIR/MYDATA /
--test-lq ./UniRestore/LoViF/dataset/test_LQ
```

## Training Pipeline
Our method consists of two main training stages:
### 📌 Stage 1: Feature Restoration
Focus on restoring features by training the `CFRM`, `Controller`, and `SC-Tuner` modules.
```
python src/main.py fit --config ./configs/train_stage1.yaml
```
### 📌 Stage 2: Task Adaptation 
Adapt restored features and diffusion priors for specific downstream tasks by training the `TFA` module.The second-phase task here still selects "ir".
```
python src/main.py fit --config ./configs/train_stage2.yaml
```

## Inference
- For validation dataset:
```
python ./src/main.py validate --config ./configs/val.yaml 
```
By default, the results will be saved to "./logs/unirestore/test". You can customize the inference detail by modifying the configuration file.The specific parameters are all consistent with those in the uploaded yaml file as mentioned above.
- [test result](https://drive.google.com/file/d/1WtclDf07pr8qv2BOfSml4b2dbq9lP6sn/view?usp=sharing)

## Reference
The references and code snippets are as follows.
```
@inproceedings{chen2025unirestore,
  title={UniRestore: Unified Perceptual and Task-Oriented Image Restoration Model Using Diffusion Prior},
  author={Chen, I and Chen, Wei-Ting and Liu, Yu-Wei and Chiang, Yuan-Chun and Kuo, Sy-Yen and Yang, Ming-Hsuan and others},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={17969--17979},
  year={2025}
}
```
