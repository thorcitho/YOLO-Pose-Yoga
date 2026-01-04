"""
Punto de entrada principal del proyecto
"""
import os
from process_reference import process_reference_image, get_saved_poses
from compare_video import compare_with_video
from compare_webcam import compare_with_webcam


def create_directories():
    """Crea las carpetas necesarias si no existen"""
    os.makedirs('reference', exist_ok=True)
    os.makedirs('videos', exist_ok=True)
    os.makedirs('output', exist_ok=True)


def list_poses():
    """Lista todas las poses guardadas"""
    poses = get_saved_poses()
    if not poses:
        print("\n📋 No hay poses guardadas aún")
    else:
        print(f"\n📋 Poses guardadas ({len(poses)}):")
        for i, pose in enumerate(poses, 1):
            print(f"   {i}. {pose}")


def main():
    create_directories()
    
    while True:
        print("\n" + "="*60)
        print(" COMPARADOR DE POSTURAS DE YOGA CON YOLO-POSE")
        print("="*60)
        
        # Mostrar poses guardadas
        poses = get_saved_poses()
        if poses:
            print(f"📋 Poses guardadas: {', '.join(poses)}")
        
        print("\nSelecciona una opción:")
        print("1. Procesar imagen de referencia")
        print("2. Comparar con video")
        print("3. Comparar con webcam en tiempo real")
        print("4. Ver lista de poses guardadas")
        print("0. Salir")
        
        opcion = input("\nOpción: ").strip()
        
        if opcion == '1':
            image_path = input("Ruta de la imagen de referencia: ").strip()
            if os.path.exists(image_path):
                process_reference_image(image_path)
            else:
                print(f"❌ Error: La imagen {image_path} no existe")
        
        elif opcion == '2':
            if not poses:
                print("❌ Primero debes procesar al menos una imagen de referencia")
                continue
            video_path = input("Ruta del video: ").strip()
            if os.path.exists(video_path):
                compare_with_video(video_path)
            else:
                print(f"❌ Error: El video {video_path} no existe")
        
        elif opcion == '3':
            if not poses:
                print("❌ Primero debes procesar al menos una imagen de referencia")
                continue
            compare_with_webcam()
        
        elif opcion == '4':
            list_poses()
        
        elif opcion == '0':
            print("\n¡Hasta luego!")
            break
        
        else:
            print("❌ Opción inválida")


if __name__ == "__main__":
    main()
