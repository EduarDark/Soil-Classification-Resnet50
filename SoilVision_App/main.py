import os
from src.gui import SoilClassifierApp
from src.model_engine import ResNetSoilModel

if __name__ == "__main__":
    # Ruta dinámica para encontrar el modelo, sin importar desde dónde se ejecute
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models", "resnet50_soil.pth")
    
    print("Cargando Pesos de ResNet50. Por favor espere...")
    
    try:
        # Inicializamos el motor de IA primero
        ai_engine = ResNetSoilModel(model_path)
        
        # Inyectamos el motor en la Interfaz Gráfica
        app = SoilClassifierApp(ai_engine)
        app.mainloop()
        
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo del modelo en {model_path}")
    except Exception as e:
        print(f"Error al iniciar la aplicación: {e}")