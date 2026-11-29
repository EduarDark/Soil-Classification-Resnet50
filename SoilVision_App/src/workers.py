import threading

class PredictionWorker(threading.Thread):
    def __init__(self, ai_model, image_path, callback):
        super().__init__()
        self.ai_model = ai_model
        self.image_path = image_path
        self.callback = callback

    def run(self):
        try:
            # Ejecuta la matemática pesada
            pred_class, conf, probs = self.ai_model.predict(self.image_path)
            # Devuelve los datos a la interfaz
            self.callback(True, (pred_class, conf, probs))
        except Exception as e:
            self.callback(False, str(e))