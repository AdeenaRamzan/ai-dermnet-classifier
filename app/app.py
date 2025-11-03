import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Device setup
device = "cuda" if torch.cuda.is_available() else "cpu"

# ✅ Cleaned-up, aesthetic class names
class_names = [
    "Acne / Rosacea",
    "Eczema",
    "Psoriasis / Lichen Planus",
    "Seborrheic Keratoses (Benign Tumors)",
    "Fungal Infections (Tinea / Candidiasis)"
]

# Load model
model_path = "/content/drive/MyDrive/dermnet_project_balanced_5_tf/models/resnet50_finetuned_best_updated_v3.pth"
model = models.resnet50(weights=None)
num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_features, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, len(class_names))
)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 🧠 Simplified 2-tier prediction system
def predict(image):
    image = Image.fromarray(image).convert("RGB")
    img_t = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(img_t)
        probs = torch.nn.functional.softmax(out, dim=1)[0]

    confidences = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
    top_idx = torch.argmax(probs)
    top_class = class_names[top_idx]
    top_prob = float(probs[top_idx])

    # 🟢 or 🔴 only
    threshold = 0.50
    if top_prob < threshold:
        result_html = f"""
        <div style='background-color:#064e3b; color:#a7f3d0; padding:18px; border-radius:12px; font-family:Outfit, sans-serif;'>
            <h3>🩺 Result: Possibly Healthy / Unknown</h3>
            <p>⚠️ The image does not strongly match any of the 5 known skin disease classes.</p>
            <p><b>Confidence:</b> {top_prob*100:.2f}%</p>
        </div>
        """
    else:
        result_html = f"""
        <div style='background-color:#7f1d1d; color:#fecaca; padding:18px; border-radius:12px; font-family:Outfit, sans-serif;'>
            <h3>🩺 Predicted Disease: {top_class}</h3>
            <p><b>Confidence:</b> {top_prob*100:.2f}%</p>
        </div>
        """

    return result_html, confidences

# 🌙 Interface setup
title = "🩺 AI Skin Disease Classifier (ResNet-50)"
description = (
    "Upload a clear skin image to predict the likely condition. "
    "Model trained on 5 balanced classes from DermNet."
)
footer = "<p style='text-align: center; color: #9ca3af;'>👩‍💻 Developed by <b>Adeena Ramzan</b> | AI SkinCare Project (ResNet-50, PyTorch)</p>"

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Upload a Skin Image"),
    outputs=[
        gr.HTML(label="Prediction Result"),
        gr.Label(num_top_classes=5, label="Class Probabilities")
    ],
    title=title,
    description=description,
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        font="Outfit"
    ),
    css="""
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600&display=swap');
        body { background-color: #111827 !important; color: #f3f4f6 !important; font-family: 'Outfit', sans-serif !important; }
        .gradio-container { background-color: #111827 !important; font-family: 'Outfit', sans-serif !important; }
        .gr-button { background-color: #2563eb !important; color: white !important; border-radius: 10px !important; font-weight: 600 !important; }
        .gr-input-label, .gr-label { color: #f3f4f6 !important; font-family: 'Outfit', sans-serif !important; }
        footer { color: #9ca3af !important; font-family: 'Outfit', sans-serif !important; }
        h1, h2, h3, h4 { color: #f9fafb !important; font-family: 'Outfit', sans-serif !important; }
        .gr-markdown { font-size: 16px !important; }
    """,
    examples=[],
    allow_flagging="never"
)

if __name__ == "__main__":
    demo.launch(share=True)
