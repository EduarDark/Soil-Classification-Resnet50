import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import torch.nn.functional as F

# 1. RECONSTRUIMOS EL ESQUELETO DE TU RED NEURONAL
class ResNetTransfer(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        # Instanciamos la arquitectura base de ResNet50
        self.model = models.resnet50()
        
        # Reconstruimos tu Clasificador Profundo exacto con Dropout 0.4
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(num_ftrs, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)

# 2. MOTOR DE LA APLICACIÓN
class ResNetSoilModel:
    def __init__(self, model_path):
        # Clases exactas extraídas de tu entrenamiento
        self.classes = [
            'Alluvial Soil', 'Arid Soil', 'Black Soil', 
            'Laterite Soil', 'Mountain Soil', 'Red Soil', 'Yellow Soil'
        ]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # A) Instanciamos la arquitectura "vacía"
        self.model = ResNetTransfer(num_classes=7)
        
        # B) Le inyectamos los pesos matemáticos (state_dict) que acabas de descargar
        # weights_only=True resuelve la advertencia de seguridad que te salió antes
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        
        self.model.to(self.device)
        self.model.eval() # Modo evaluación

        # C) Preprocesamiento (Idéntico a tu val_transform)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, image_path):
        image = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()
            
        confidence = max(probabilities) * 100
        predicted_class = self.classes[probabilities.argmax()]
        
        # Formatear el diccionario de probabilidades para el gráfico
        prob_dict = dict(zip(self.classes, probabilities))
        
        return predicted_class, confidence, prob_dict