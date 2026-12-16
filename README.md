# DrowsAlert

DrowsAlert estimates eye closure and yawning from facial images. The Streamlit interface accepts camera snapshots and uploaded images. The desktop script processes a webcam feed or a folder of images. Use this project for experiments only. Its predictions can be wrong and should never guide driving decisions.

## Set up the environment

Use Python 3 in a fresh virtual environment. Building dlib from source may require CMake and a C++ compiler.

```bash
git clone https://github.com/Idhant-Mehta/UCS532-Computer-Vision-GAMMA.git
cd UCS532-Computer-Vision-GAMMA
python -m pip install -r requirements.txt
python -m pip install scikit-image scikit-learn joblib
```

## Train the eye classifier

Both interfaces load `eye_svm_model.pkl` from the working directory. Train it once from the repository root.

```bash
python train_eye_svm.py
```

The [training script](train_eye_svm.py) attempts to download the MRL Eye Dataset. If you already have labeled images, put them in `eye_dataset/open/` and `eye_dataset/closed/` and run `python train_eye_svm.py --skip-download`. Confirm that the model file exists before launching either interface.

## Run the web app

```bash
python -m streamlit run app.py
```

Open the URL printed by Streamlit. Capture a photo or upload images and inspect the eye scores and mouth aspect ratio. The sidebar lets you adjust detection thresholds.

## Run the desktop app

The requirements file installs headless OpenCV. The desktop script uses OpenCV windows, so switch to the GUI build in your desktop environment.

```bash
python -m pip uninstall opencv-python-headless
python -m pip install opencv-python
python driver_3_python.py
```

Choose **1** for a webcam or **2** for an image folder.

## How it works

dlib locates faces. The [vision pipeline](classical_cv_pipeline.py) uses Haar cascades to locate facial regions, combines HOG features and an SVM with geometric measurements to estimate eye state, and uses mouth aspect ratio to flag possible yawns.

## Authors

| # | Name | Roll No. | GitHub |
|---|------|----------|--------|
| 1 | **Sherry Singh** | 102323042 | [@sherrysingh1410](https://github.com/sherrysingh1410) |
| 2 | **Idhant Mehta** | 102323064 | [@Idhant-Mehta](https://github.com/Idhant-Mehta) |
| 3 | **Sparsh** | 102323080 | [@sparsh0106](https://github.com/sparsh0106) |
| 4 | **Garv Talwar** | 102373005 | [@garvtalwar](https://github.com/garvtalwar) |
