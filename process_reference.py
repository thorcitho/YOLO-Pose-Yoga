"""
Script para procesar y guardar imagen de referencia
"""
import os
import cv2
import numpy as np
import pickle
from pose_detector import PoseDetector
from visualizer import draw_skeleton
from utils import normalize_keypoints


def get_saved_poses():
    """
    Obtiene la lista de poses guardadas en la carpeta reference.
    
    Returns:
        lista de nombres de poses (sin extensión)
    """
    poses = []
    if os.path.exists('reference'):
        for file in os.listdir('reference'):
            if file.endswith('.pkl'):
                poses.append(file.replace('.pkl', ''))
    return poses


def process_reference_image(image_path, pose_name=None):
    """
    Procesa una imagen de referencia y guarda los keypoints normalizados.
    
    Args:
        image_path: ruta a la imagen de referencia
        pose_name: nombre para identificar la pose (opcional)
    """
    # Pedir nombre si no se proporciona
    if pose_name is None:
        pose_name = input("Nombre para esta pose (ej: arbol, guerrero, cobra): ").strip()
        if not pose_name:
            pose_name = "pose_default"
    
    # Limpiar nombre (solo letras, números y guiones bajos)
    pose_name = "".join(c if c.isalnum() or c == '_' else '_' for c in pose_name)
    
    save_path = f'reference/{pose_name}.pkl'
    vis_path = f'reference/{pose_name}_visualized.jpg'
    
    # Inicializar detector
    detector = PoseDetector()
    
    # Cargar imagen
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Error: No se pudo cargar la imagen {image_path}")
        return None
    
    # Detectar pose
    keypoints = detector.detect(image)
    
    if keypoints is None:
        print("❌ No se detectó ninguna persona en la imagen")
        return None
    
    # Normalizar keypoints
    keypoints_normalized = normalize_keypoints(keypoints)
    
    # Guardar keypoints normalizados
    with open(save_path, 'wb') as f:
        pickle.dump(keypoints_normalized, f)
    
    # Visualizar
    img_vis = draw_skeleton(image, keypoints)
    cv2.imwrite(vis_path, img_vis)
    
    print(f"\n✓ Pose '{pose_name}' procesada y guardada")
    print(f"  → Keypoints: {save_path}")
    print(f"  → Visualización: {vis_path}")
    
    # Mostrar poses disponibles
    poses = get_saved_poses()
    print(f"\n📋 Poses guardadas ({len(poses)}): {', '.join(poses)}")
    
    return keypoints_normalized


def select_reference_pose():
    """
    Muestra las poses disponibles y permite seleccionar una.
    
    Returns:
        ruta al archivo .pkl seleccionado o None
    """
    poses = get_saved_poses()
    
    if not poses:
        print("❌ No hay poses de referencia guardadas")
        print("   Primero procesa una imagen (opción 1 del menú)")
        return None
    
    print("\n📋 Poses de referencia disponibles:")
    for i, pose in enumerate(poses, 1):
        print(f"   {i}. {pose}")
    
    while True:
        try:
            selection = input("\nSelecciona una pose (número): ").strip()
            idx = int(selection) - 1
            if 0 <= idx < len(poses):
                selected_path = f'reference/{poses[idx]}.pkl'
                print(f"✓ Pose seleccionada: {poses[idx]}")
                return selected_path
            else:
                print("❌ Número fuera de rango")
        except ValueError:
            print("❌ Ingresa un número válido")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python process_reference.py <ruta_imagen> [nombre_pose]")
        print("Ejemplo: python process_reference.py reference/yoga.jpg arbol")
    else:
        pose_name = sys.argv[2] if len(sys.argv) > 2 else None
        process_reference_image(sys.argv[1], pose_name)
