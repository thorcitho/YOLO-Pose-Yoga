"""
Script para comparar pose en tiempo real con webcam
"""
import os
import cv2
import pickle
from pose_detector import PoseDetector
from visualizer import draw_pose_comparison, draw_score, draw_no_detection, draw_feedback, draw_angles
from utils import normalize_keypoints, compare_poses, generate_feedback, calculate_joint_angles
from process_reference import select_reference_pose


def get_camera_source():
    """
    Permite seleccionar la fuente de cámara.
    
    Returns:
        fuente de video (int para webcam local, str para IP webcam)
    """
    print("\n📷 Selecciona la fuente de cámara:")
    print("   1. Webcam local (cámara de la PC)")
    print("   2. IP Webcam (cámara del celular)")
    
    while True:
        option = input("\nOpción: ").strip()
        
        if option == '1':
            return 0  # Webcam local por defecto
        
        elif option == '2':
            print("\n📱 Configuración de IP Webcam:")
            print("   1. Abre IP Webcam en tu celular")
            print("   2. Presiona 'Iniciar servidor'")
            print("   3. Copia la dirección IP que aparece (ej: 192.168.1.100:8080)")
            
            ip_address = input("\nIngresa la IP (ej: 192.168.1.100:8080): ").strip()
            
            # Limpiar la URL si el usuario puso http://
            ip_address = ip_address.replace("http://", "").replace("/video", "")
            
            # Construir URL del stream
            stream_url = f"http://{ip_address}/video"
            print(f"✓ Conectando a: {stream_url}")
            return stream_url
        
        else:
            print("❌ Opción inválida")


def compare_with_webcam(reference_path=None, camera_source=None):
    """
    Compara poses en tiempo real desde la webcam.
    
    Args:
        reference_path: ruta a los keypoints de referencia (opcional)
        camera_source: fuente de cámara (int o URL string)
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
    
    # Seleccionar fuente de cámara si no se especifica
    if camera_source is None:
        camera_source = get_camera_source()
    
    # Inicializar detector
    detector = PoseDetector()
    
    # Abrir cámara
    cap = cv2.VideoCapture(camera_source)
    
    # Configuración específica para IP Webcam
    if isinstance(camera_source, str):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reducir buffer para menos latencia
    
    if not cap.isOpened():
        print(f"❌ Error: No se pudo conectar a la cámara")
        if isinstance(camera_source, str):
            print("   Verifica que IP Webcam esté activo y la IP sea correcta")
        return
    
    print("\n✓ Cámara conectada")
    print(f"Comparando con pose: {pose_name}")
    print("Controles: 'q' = salir, 'r' = grabar, 's' = detener grabación, 'a' = toggle ángulos")
    
    recording = False
    show_angles = True  # Mostrar ángulos por defecto
    out = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠ Error leyendo frame, reconectando...")
            cap.release()
            cap = cv2.VideoCapture(camera_source)
            continue
        
        # Detectar pose del usuario
        kpts_user = detector.detect(frame)
        
        if kpts_user is not None:
            # Normalizar
            kpts_user_normalized = normalize_keypoints(kpts_user)
            
            # Comparar poses
            score, similarities = compare_poses(kpts_ref_normalized, kpts_user_normalized)
            
            # Generar feedback
            feedback = generate_feedback(similarities)
            
            # Calcular ángulos
            angles = calculate_joint_angles(kpts_user)
            
            # Visualizar
            frame_vis = draw_pose_comparison(frame, kpts_user, similarities)
            frame_vis = draw_score(frame_vis, score)
            frame_vis = draw_feedback(frame_vis, feedback)
            
            # Mostrar ángulos si está activado
            if show_angles:
                frame_vis = draw_angles(frame_vis, angles, kpts_user)
        else:
            frame_vis = draw_no_detection(frame)
        
        # Mostrar nombre de pose en la esquina inferior
        cv2.putText(frame_vis, f'Pose: {pose_name}', (30, frame_vis.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Indicador de ángulos
        angles_status = "ON" if show_angles else "OFF"
        cv2.putText(frame_vis, f'Angulos: {angles_status}', (frame_vis.shape[1] - 150, frame_vis.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Indicador de grabación
        if recording:
            cv2.circle(frame_vis, (frame_vis.shape[1] - 30, 30), 10, (0, 0, 255), -1)
            cv2.putText(frame_vis, 'REC', (frame_vis.shape[1] - 80, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            out.write(frame_vis)
        
        cv2.imshow('Yoga Pose Comparator', frame_vis)
        
        key = cv2.waitKey(1) & 0xFF
        
        # Salir
        if key == ord('q'):
            break
        
        # Toggle ángulos
        elif key == ord('a'):
            show_angles = not show_angles
            print(f"📐 Ángulos: {'activados' if show_angles else 'desactivados'}")
        
        # Iniciar grabación
        elif key == ord('r') and not recording:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(f'output/webcam_{pose_name}.mp4', fourcc, 20.0,
                                (frame.shape[1], frame.shape[0]))
            recording = True
            print("▶ Grabación iniciada")
        
        # Detener grabación
        elif key == ord('s') and recording:
            out.release()
            recording = False
            print(f"⏹ Grabación detenida - Guardado en output/webcam_{pose_name}.mp4")
    
    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()
    print("\n✓ Cámara cerrada")


if __name__ == "__main__":
    compare_with_webcam()
