import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(page_title="Oral Cancer Detection")
st.title("Oral Cancer Detection")
st.write("Mouth ki photo upload karo")

@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, 2)
    )
    model.load_state_dict(torch.load("oral_cancer_model.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()
class_names = ["cancer", "non_cancer"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

file = st.file_uploader("Photo chuno", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded Photo", use_column_width=True)
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        prob = torch.softmax(out, dim=1)[0]
        pred = class_names[prob.argmax().item()]
        conf = prob.max().item() * 100
    st.success(f"Prediction: {pred}")
    st.info(f"Confidence: {conf:.2f}%")
    st.write(f"Cancer: {prob[0].item()*100:.2f}% | Non-Cancer: {prob[1].item()*100:.2f}%")