# DeepWaterNet

DeepWaterNet is a deep learning-based framework for accurate and efficient binary segmentation of surface water bodies using multispectral satellite imagery.

## Project Overview

This project implements a lightweight and scalable model architecture capable of learning spatial and spectral features from Sentinel-2 data, supported by a complete preprocessing and training pipeline, to enable automated and high-resolution surface water mapping.

## Features

- End-to-end deep learning model for water body segmentation
- Robust data preprocessing pipeline
- MobileNetV2-inspired encoder with ASPP-based decoder
- Efficient TFRecord serialization for scalable training
- Comprehensive visualization and validation tools

## Project Structure

```
DeepWaterNet/
├── config/
│   └── config.py
├── data/
│   ├── preprocessing.py
│   └── tfrecord_utils.py
├── models/
│   ├── encoder.py
│   ├── decoder.py
│   └── deepwaternet.py
├── utils/
│   ├── visualization.py
│   └── metrics.py
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/DeepWaterNet.git
cd DeepWaterNet
```

2. Create a virtual environment and activate it:
```bash
python -m venv env
source env/bin/activate  # On Windows: env\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Data Preparation:
   - Place your Sentinel-2 imagery in the appropriate directories
   - Run preprocessing scripts to generate TFRecords

2. Training:
```bash
python train.py
```

3. Prediction:
```bash
python predict.py --input_path /path/to/image --output_path /path/to/save
```

## Model Architecture

The DeepWaterNet architecture consists of:
- MobileNetV2-inspired encoder with depthwise separable convolutions
- ASPP-based decoder for multi-scale context integration
- Skip connections for preserving spatial details

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Sentinel-2 satellite imagery provided by ESA
- TensorFlow and Keras for deep learning framework
- GDAL for geospatial data processing 