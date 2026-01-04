"""
Script para comparar pose con un video
"""
import os
import cv2
import pickle
from pose_detector import PoseDetector
from visualizer import draw_pose_comparison, draw_score, draw_no_detection
from utils import normalize_keypoints, compare_poses
from config import FPS_OUTPUT, CODEC
from process_reference import select_reference_pose


def compare_with_video(video_path, reference_path=None,
                       output_path='output/comparison_video.mp4'):
    """
    Compara poses de un video con una pose de referencia.
    """
    # Si no se especifica pose, mostrar selector
    if reference_path is None:
        reference_path = select_reference_pose()
        if reference_path is None:
            return
    
    # Verificar que existe la pose de referencia
    if not os.path.exists(reference_path):
        print(f"❌ Error: No existe la pose de referencia en {reference_path}")
        print("   Primero procesa una imagen de referencia (opción 1 del menú)")
        return
    
    # Cargar pose de referencia
    with open(reference_path, 'rb') as f:
        kpts_ref_normalized = pickle.load(f)
    
    pose_name = os.path.basename(reference_path).replace('.pkl', '')
    print(f"✓ Pose de referencia '{pose_name}' cargada")
    
    # Inicializar detector
    detector = PoseDetector()
    
    # Abrir video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error: No se pudo abrir el video {video_path}")
        return
    
    # Configurar output
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*CODEC)
    out = cv2.VideoWriter(output_path, fourcc, FPS_OUTPUT, (width, height))
    
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\nProcesando {total_frames} frames...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detectar pose del usuario
        kpts_user = detector.detect(frame)
        
        if kpts_user is not None:
            # Normalizar
            kpts_user_normalized = normalize_keypoints(kpts_user)
            
            # Comparar poses
            score, similarities = compare_poses(kpts_ref_normalized, kpts_user_normalized)
            
            # Visualizar
            frame_vis = draw_pose_comparison(frame, kpts_user, similarities)
            frame_vis = draw_score(frame_vis, score)
        else:
            frame_vis = draw_no_detection(frame)
        
        out.write(frame_vis)
        frame_count += 1
        
        # Mostrar progreso
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Progreso: {progress:.1f}% ({frame_count}/{total_frames} frames)")
    
    cap.release()
    out.release()
    
    print(f"\n✓ Video procesado: {frame_count} frames")
    print(f"✓ Resultado guardado en {output_path}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python compare_video.py <ruta_video>")
        print("Ejemplo: python compare_video.py videos/mi_yoga.mp4")
    else:
        compare_with_video(sys.argv[1])
