<p align="center">
  <img src="https://pennstatehealthnews.org/wp-content/uploads/2023/07/AI_1200.jpg"
       alt="AI Dermatology Interface" width="100%">
</p>

<h1 align="center">🩺 AI DermNet Skin Disease Classifier</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue.svg" alt="Python Version">
  <a href="https://huggingface.co/spaces/AdeenaRamzan93/AI-DermNet-Classifier">
    <img src="https://img.shields.io/badge/🚀_Live_Demo-Hugging_Face_Spaces-blue?logo=huggingface&logoColor=white" alt="Hugging Face Space">
  </a>
</p>

---

## 📚 Table of Contents
- [Project Overview](#project-overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Architecture & Workflow](#architecture--workflow)
- [Dataset](#dataset)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Results & Metrics](#results--metrics)
- [Disclaimer](#disclaimer)
- [Acknowledgments](#acknowledgments)
- [License](#license)

---

## 🧑‍💻 Project Overview <a name="project-overview"></a>
**AI DermNet Skin Disease Classifier** is a deep learning–powered web application designed to classify five common skin conditions using the DermNet skin disease dataset.  
It leverages **transfer learning with PyTorch** and features a **Gradio interface** for an intuitive user experience.  
The model is deployed live on **Hugging Face Spaces** for instant access and testing.

---

## ✨ Features <a name="features"></a>
- Fine-tuned **ResNet-50 (v6)** model using both DermNet and web-sourced images for stronger generalization.  
- Covers **5 skin disease categories**:
  1. Acne & Rosacea  
  2. Eczema  
  3. Psoriasis & Lichen Planus  
  4. Seborrheic Keratoses & Benign Tumors  
  5. Tinea / Ringworm / Candidiasis (Fungal)  
- Advanced data augmentation (sharpening, color jitter, perspective warp).  
- Smart confidence threshold — returns *“Possibly Healthy/Unknown”* if prediction is weak.  
- Rapid inference via Gradio UI, accessible on both desktop and mobile.  
- Fully reproducible GitHub pipeline (training, evaluation, deployment).

---

## 🛠 Tech Stack <a name="tech-stack"></a>
- **Deep Learning:** PyTorch, torchvision  
- **Architecture:** ResNet-50, Transfer Learning  
- **Data Processing:** NumPy, Pandas, PIL  
- **Visualization:** Matplotlib, Seaborn  
- **Web Frontend:** Gradio  
- **Deployment:** Hugging Face Spaces  
- **Version Control:** Git, GitHub

---

## 📐 Architecture & Workflow <a name="architecture--workflow"></a>
1. **Data Collection & Preprocessing** – balanced_5_800 + `data/web_extra` folders  
2. **Model Training Phases**
   - Base fine-tuning (**v3**) → val ≈ 76 %  
   - Web-augmented fine-tuning (**v5**) → val ≈ 77.2 %  
   - Class-focused fine-tuning (**v6**) → val ≈ 78.3 %  
3. **Evaluation** – Confusion matrix, recall, precision per class  
4. **Deployment** – `app.py` loads v6 → Gradio UI  
5. **Documentation & Release** – GitHub + Hugging Face

---
 
## 📂 Dataset <a name="dataset"></a>
- **DermNet Dataset (Kaggle):** [Skin Diseases – DermNet](https://www.kaggle.com/datasets/shubhamgoel27/dermnet)  
- **Additional Web Images:** curated under `data/web_extra` for improved robustness.

---

## 🧬 Installation <a name="installation"></a>
```bash
git clone https://github.com/wenawa/ai_skin.git
cd dermnet_project_balanced_5_tf
pip install -r requirements.txt
```

---


## ▶ Quick Start <a name="quick-start"></a>
```bash
python app/app.py  
```
## 📊 Results & Metrics
| Version | Description                | Val Accuracy |
| ------- | -------------------------- | ------------ |
| **v3**  | Base fine-tuning           | ~76.3 %      |
| **v5**  | + Web-sourced augmentation | ~77.2 %      |
| **v6**  | Eczema-focused fine-tune   | **~78.3 %**  |

---

## Per-Class Report (v6) <a name="results--metrics"></a>
- Acne & Rosacea: 97 %
- Eczema: 76 %
- Psoriasis: 66 %
- Seborrheic: 79 %
- Tinea/Fungal: 72 %

---


## ⚠️ Disclaimer <a name="disclaimer"></a>
This project is a research prototype.
It is not a substitute for professional medical diagnosis or treatment.
Always consult a licensed dermatologist for accurate clinical advice.
The developers make no warranties regarding accuracy or suitability.
Use at your own risk.


---


## 🙏 Acknowledgments <a name="acknowledgments"></a>
- Dataset credit: DermNet NZ
- Model & tools: PyTorch, Gradio, Hugging Face
- Developed by <b>Adeena Ramzan</b>

---

## 📝 License <a name="license"></a>
This project is licensed under the [MIT License](./LICENSE).

---

<p align="center">
  <b>Connect with me 🌐</b>
</p>

<p align="center">
  <a href="https://github.com/AdeenaRamzan" target="_blank">
    <img src="https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/>
  </a>
  <a href="https://huggingface.co/spaces/AdeenaRamzan93" target="_blank">
    <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"/>
  </a>
  <a href="https://www.linkedin.com/in/adeena-ramzan65/" target="_blank">
    <img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/>
  </a>
</p>

<p align="center">
  <sub>👩‍💻 Developed by <b>Adeena Ramzan</b> | © 2025</sub>
</p>
 
