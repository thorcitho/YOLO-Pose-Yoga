"""
Clase para detección de poses con YOLO
"""
from ultralytics import YOLO
import numpy as np
from config import MODEL_NAME


class PoseDetector:
    def __init__(self, model_name=MODEL_NAME):
        """
        Inicializa el detector de poses.
        
        Args:
            model_name: nombre del modelo YOLO a usar
        """
        self.model = YOLO(model_name)
        print(f"✓ Modelo {model_name} cargado exitosamente")
    
    def detect(self, image):
        """
        Detecta pose en una imagen.
        
        Args:
            image: imagen en formato numpy array (BGR)
            
        Returns:
            keypoints: array (17, 2) o None si no se detecta persona
        """
        results = self.model(image, verbose=False)[0]
        
        if len(results.keypoints) > 0:
            # Extraer keypoints de la primera persona detectada
            keypoints = results.keypoints.xy[0].cpu().numpy()
            return keypoints
        
        return None
    
    def detect_multiple(self, image):
        """
        Detecta múltiples personas en una imagen.
        
        Returns:
            lista de keypoints
        """
        results = self.model(image, verbose=False)[0]
        
        if len(results.keypoints) > 0:
            all_keypoints = []
            for kpts in results.keypoints.xy:
                all_keypoints.append(kpts.cpu().numpy())
            return all_keypoints
        
        return []
