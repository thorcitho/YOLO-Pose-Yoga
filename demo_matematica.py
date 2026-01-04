"""
Demostración visual de la formulación matemática
Este script genera visualizaciones para explicar los conceptos matemáticos
usados en el comparador de posturas de yoga.

Ejecutar: python demo_matematica.py
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import os

# Crear carpeta para guardar las imágenes
os.makedirs('output/demo_matematica', exist_ok=True)


def demo_similitud_coseno():
    """
    Demuestra visualmente la Similitud del Coseno con diferentes casos.
    """
    print("\n" + "="*60)
    print(" DEMOSTRACIÓN: SIMILITUD DEL COSENO")
    print("="*60)
    
    # Crear figura
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Similitud del Coseno entre Vectores', fontsize=16, fontweight='bold')
    
    # Casos de ejemplo
    casos = [
        {
            'titulo': 'Vectores Idénticos (cos θ = 1.0)',
            'v1': np.array([1, 0]),
            'v2': np.array([1, 0]),
            'descripcion': 'Misma dirección = Pose perfecta'
        },
        {
            'titulo': 'Vectores Similares (cos θ ≈ 0.87)',
            'v1': np.array([1, 0]),
            'v2': np.array([0.87, 0.5]),
            'descripcion': 'Diferencia de ~30° = Pose aceptable'
        },
        {
            'titulo': 'Vectores Perpendiculares (cos θ = 0)',
            'v1': np.array([1, 0]),
            'v2': np.array([0, 1]),
            'descripcion': 'Ángulo 90° = Pose muy diferente'
        },
        {
            'titulo': 'Vectores Opuestos (cos θ = -1.0)',
            'v1': np.array([1, 0]),
            'v2': np.array([-1, 0]),
            'descripcion': 'Dirección opuesta = Pose invertida'
        }
    ]
    
    for idx, caso in enumerate(casos):
        ax = axes[idx // 2, idx % 2]
        v1, v2 = caso['v1'], caso['v2']
        
        # Calcular similitud
        dot = np.dot(v1, v2)
        norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
        cos_sim = dot / (norm1 * norm2)
        
        # Dibujar vectores
        ax.quiver(0, 0, v1[0], v1[1], angles='xy', scale_units='xy', scale=1, 
                  color='blue', width=0.03, label='Referencia (A)')
        ax.quiver(0, 0, v2[0], v2[1], angles='xy', scale_units='xy', scale=1, 
                  color='red', width=0.03, label='Usuario (B)')
        
        # Configurar ejes
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='k', linewidth=0.5)
        ax.axvline(x=0, color='k', linewidth=0.5)
        
        # Título y texto
        ax.set_title(caso['titulo'], fontsize=11, fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        
        # Mostrar cálculo
        puntaje = ((cos_sim + 1) / 2) * 100
        ax.text(0, -1.3, f"cos(θ) = {cos_sim:.2f} → Puntaje: {puntaje:.0f}%", 
                ha='center', fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        ax.text(0, -1.1, caso['descripcion'], ha='center', fontsize=9, style='italic')
    
    plt.tight_layout()
    plt.savefig('output/demo_matematica/1_similitud_coseno.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Guardado: output/demo_matematica/1_similitud_coseno.png")
    
    # Mostrar fórmula en consola
    print("\n📐 FÓRMULA DE SIMILITUD DEL COSENO:")
    print("─" * 40)
    print("              A · B")
    print("  cos(θ) = ───────────")
    print("           ||A|| × ||B||")
    print("─" * 40)
    print("\nDonde:")
    print("  A · B = Producto punto (suma de Ai × Bi)")
    print("  ||A|| = Magnitud del vector A = √(Σ Ai²)")
    print("\nConversión a puntaje 0-100:")
    print("  puntaje = ((cos(θ) + 1) / 2) × 100")


def demo_normalizacion():
    """
    Demuestra el proceso de normalización de keypoints.
    """
    print("\n" + "="*60)
    print(" DEMOSTRACIÓN: NORMALIZACIÓN DE KEYPOINTS")
    print("="*60)
    
    # Simular keypoints de dos personas de diferente tamaño
    # Persona 1: pequeña (1.50m simulado)
    persona1_original = np.array([
        [100, 50],   # Nariz
        [90, 45],    # Ojo izq
        [110, 45],   # Ojo der
        [85, 50],    # Oreja izq
        [115, 50],   # Oreja der
        [80, 100],   # Hombro izq
        [120, 100],  # Hombro der
        [60, 150],   # Codo izq
        [140, 150],  # Codo der
        [50, 200],   # Muñeca izq
        [150, 200],  # Muñeca der
        [85, 200],   # Cadera izq
        [115, 200],  # Cadera der
        [80, 280],   # Rodilla izq
        [120, 280],  # Rodilla der
        [75, 360],   # Tobillo izq
        [125, 360],  # Tobillo der
    ], dtype=float)
    
    # Persona 2: grande (1.90m simulado) - misma pose pero más grande
    persona2_original = np.array([
        [200, 100],   # Nariz
        [180, 90],    # Ojo izq
        [220, 90],    # Ojo der
        [170, 100],   # Oreja izq
        [230, 100],   # Oreja der
        [160, 200],   # Hombro izq
        [240, 200],   # Hombro der
        [120, 300],   # Codo izq
        [280, 300],   # Codo der
        [100, 400],   # Muñeca izq
        [300, 400],   # Muñeca der
        [170, 400],   # Cadera izq
        [230, 400],   # Cadera der
        [160, 560],   # Rodilla izq
        [240, 560],   # Rodilla der
        [150, 720],   # Tobillo izq
        [250, 720],   # Tobillo der
    ], dtype=float)
    
    def normalizar(kpts):
        centroid = np.mean(kpts, axis=0)
        normalized = kpts - centroid
        max_dist = np.max(np.linalg.norm(normalized, axis=1))
        normalized = normalized / max_dist
        return normalized, centroid, max_dist
    
    p1_norm, c1, d1 = normalizar(persona1_original)
    p2_norm, c2, d2 = normalizar(persona2_original)
    
    # Crear figura comparativa
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.suptitle('Normalización: Invariancia a Escala y Posición', fontsize=14, fontweight='bold')
    
    # Plot 1: Originales
    ax1 = axes[0]
    ax1.scatter(persona1_original[:, 0], persona1_original[:, 1], c='blue', s=50, label='Persona pequeña')
    ax1.scatter(persona2_original[:, 0], persona2_original[:, 1], c='red', s=50, label='Persona grande')
    ax1.set_title('Antes: Diferentes tamaños', fontweight='bold')
    ax1.set_xlabel('X (píxeles)')
    ax1.set_ylabel('Y (píxeles)')
    ax1.legend()
    ax1.invert_yaxis()
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Proceso
    ax2 = axes[1]
    ax2.text(0.5, 0.9, 'PASO 1: Centrar', fontsize=12, fontweight='bold', 
             ha='center', transform=ax2.transAxes)
    ax2.text(0.5, 0.75, 'Calcular centroide C = promedio(x, y)', fontsize=10, 
             ha='center', transform=ax2.transAxes)
    ax2.text(0.5, 0.65, 'Restar: P\' = P - C', fontsize=10, 
             ha='center', transform=ax2.transAxes)
    ax2.text(0.5, 0.5, 'PASO 2: Escalar', fontsize=12, fontweight='bold', 
             ha='center', transform=ax2.transAxes)
    ax2.text(0.5, 0.35, 'Encontrar distancia máxima al centro', fontsize=10, 
             ha='center', transform=ax2.transAxes)
    ax2.text(0.5, 0.25, 'Dividir: P\'\' = P\' / max_dist', fontsize=10, 
             ha='center', transform=ax2.transAxes)
    ax2.text(0.5, 0.1, '→ Todos los puntos quedan en [-1, 1]', fontsize=10, 
             ha='center', transform=ax2.transAxes, style='italic',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    ax2.axis('off')
    ax2.set_title('Proceso de Normalización', fontweight='bold')
    
    # Plot 3: Normalizados
    ax3 = axes[2]
    ax3.scatter(p1_norm[:, 0], p1_norm[:, 1], c='blue', s=50, label='Persona pequeña')
    ax3.scatter(p2_norm[:, 0], p2_norm[:, 1], c='red', s=50, marker='x', label='Persona grande')
    ax3.set_title('Después: Misma escala y posición', fontweight='bold')
    ax3.set_xlabel('X (normalizado)')
    ax3.set_ylabel('Y (normalizado)')
    ax3.legend()
    ax3.invert_yaxis()
    ax3.set_xlim(-1.2, 1.2)
    ax3.set_ylim(-1.2, 1.2)
    ax3.set_aspect('equal')
    ax3.grid(True, alpha=0.3)
    ax3.axhline(y=0, color='k', linewidth=0.5)
    ax3.axvline(x=0, color='k', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig('output/demo_matematica/2_normalizacion.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Guardado: output/demo_matematica/2_normalizacion.png")


def demo_angulos_articulares():
    """
    Demuestra el cálculo de ángulos articulares.
    """
    print("\n" + "="*60)
    print(" DEMOSTRACIÓN: CÁLCULO DE ÁNGULOS ARTICULARES")
    print("="*60)
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle('Cálculo de Ángulos en Articulaciones', fontsize=14, fontweight='bold')
    
    ejemplos = [
        {
            'titulo': 'Codo Extendido (180°)',
            'puntos': [(0, 2), (2, 2), (4, 2)],  # Hombro, Codo, Muñeca
            'nombres': ['Hombro', 'Codo', 'Muñeca']
        },
        {
            'titulo': 'Codo Flexionado (90°)',
            'puntos': [(0, 2), (2, 2), (2, 0)],
            'nombres': ['Hombro', 'Codo', 'Muñeca']
        },
        {
            'titulo': 'Codo Semi-flexionado (135°)',
            'puntos': [(0, 2), (2, 2), (3.4, 0.6)],
            'nombres': ['Hombro', 'Codo', 'Muñeca']
        }
    ]
    
    for idx, ej in enumerate(ejemplos):
        ax = axes[idx]
        pts = ej['puntos']
        
        # Dibujar segmentos
        for i in range(len(pts)-1):
            ax.plot([pts[i][0], pts[i+1][0]], [pts[i][1], pts[i+1][1]], 
                    'b-', linewidth=3)
        
        # Dibujar puntos
        for i, (x, y) in enumerate(pts):
            color = 'red' if i == 1 else 'blue'
            ax.scatter(x, y, c=color, s=200, zorder=5)
            ax.annotate(ej['nombres'][i], (x, y), xytext=(0, 15), 
                       textcoords='offset points', ha='center', fontsize=10)
        
        # Calcular ángulo
        p1, p2, p3 = [np.array(p) for p in pts]
        v1 = p1 - p2
        v2 = p3 - p2
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        angle = np.arccos(np.clip(cos_angle, -1, 1)) * 180 / np.pi
        
        # Dibujar arco del ángulo
        theta1 = np.arctan2(v1[1], v1[0]) * 180 / np.pi
        theta2 = np.arctan2(v2[1], v2[0]) * 180 / np.pi
        
        ax.set_xlim(-1, 5)
        ax.set_ylim(-1, 4)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'{ej["titulo"]}\nÁngulo calculado: {angle:.0f}°', fontweight='bold')
        
        # Mostrar fórmula
        ax.text(2, -0.5, f'θ = arccos((BA·BC)/(|BA|×|BC|))', 
                ha='center', fontsize=9, style='italic')
    
    plt.tight_layout()
    plt.savefig('output/demo_matematica/3_angulos_articulares.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Guardado: output/demo_matematica/3_angulos_articulares.png")
    
    print("\n📐 FÓRMULA DE ÁNGULO ARTICULAR:")
    print("─" * 40)
    print("  θ = arccos( (BA · BC) / (|BA| × |BC|) ) × (180/π)")
    print("─" * 40)
    print("\nDonde:")
    print("  BA = vector desde articulación hacia punto A")
    print("  BC = vector desde articulación hacia punto C")
    print("  θ  = ángulo en la articulación (en grados)")


def demo_esqueleto_keypoints():
    """
    Muestra el esqueleto con los 17 keypoints COCO.
    """
    print("\n" + "="*60)
    print(" DEMOSTRACIÓN: KEYPOINTS COCO (17 puntos)")
    print("="*60)
    
    # Crear imagen
    img = np.ones((600, 400, 3), dtype=np.uint8) * 255
    
    # Keypoints de ejemplo (pose de pie)
    keypoints = [
        (200, 80),   # 0: Nariz
        (185, 65),   # 1: Ojo izq
        (215, 65),   # 2: Ojo der
        (170, 75),   # 3: Oreja izq
        (230, 75),   # 4: Oreja der
        (150, 150),  # 5: Hombro izq
        (250, 150),  # 6: Hombro der
        (120, 250),  # 7: Codo izq
        (280, 250),  # 8: Codo der
        (100, 350),  # 9: Muñeca izq
        (300, 350),  # 10: Muñeca der
        (170, 320),  # 11: Cadera izq
        (230, 320),  # 12: Cadera der
        (165, 430),  # 13: Rodilla izq
        (235, 430),  # 14: Rodilla der
        (160, 540),  # 15: Tobillo izq
        (240, 540),  # 16: Tobillo der
    ]
    
    # Conexiones del esqueleto
    conexiones = [
        (0, 1), (0, 2), (1, 3), (2, 4),  # Cara
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Brazos
        (5, 11), (6, 12), (11, 12),  # Torso
        (11, 13), (13, 15), (12, 14), (14, 16)  # Piernas
    ]
    
    # Nombres de keypoints
    nombres = [
        '0:Nariz', '1:Ojo_I', '2:Ojo_D', '3:Oreja_I', '4:Oreja_D',
        '5:Hombro_I', '6:Hombro_D', '7:Codo_I', '8:Codo_D',
        '9:Muñeca_I', '10:Muñeca_D', '11:Cadera_I', '12:Cadera_D',
        '13:Rodilla_I', '14:Rodilla_D', '15:Tobillo_I', '16:Tobillo_D'
    ]
    
    # Dibujar conexiones
    for i, j in conexiones:
        cv2.line(img, keypoints[i], keypoints[j], (200, 200, 200), 2)
    
    # Dibujar keypoints con números
    for i, (x, y) in enumerate(keypoints):
        # Punto
        color = (0, 0, 255) if i < 5 else (0, 150, 0) if i < 11 else (255, 0, 0)
        cv2.circle(img, (x, y), 8, color, -1)
        cv2.circle(img, (x, y), 8, (0, 0, 0), 1)
        
        # Número
        cv2.putText(img, str(i), (x-5, y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Leyenda
    cv2.putText(img, 'KEYPOINTS COCO:', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.circle(img, (20, 50), 8, (0, 0, 255), -1)
    cv2.putText(img, 'Cara (0-4)', (35, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.circle(img, (20, 70), 8, (0, 150, 0), -1)
    cv2.putText(img, 'Brazos (5-10)', (35, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.circle(img, (20, 90), 8, (255, 0, 0), -1)
    cv2.putText(img, 'Piernas (11-16)', (35, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    cv2.imwrite('output/demo_matematica/4_keypoints_coco.png', img)
    print("✓ Guardado: output/demo_matematica/4_keypoints_coco.png")


def demo_conversion_puntaje():
    """
    Muestra gráficamente la conversión de similitud a puntaje.
    """
    print("\n" + "="*60)
    print(" DEMOSTRACIÓN: CONVERSIÓN SIMILITUD → PUNTAJE")
    print("="*60)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Generar datos
    cos_values = np.linspace(-1, 1, 100)
    puntajes = ((cos_values + 1) / 2) * 100
    
    # Graficar
    ax.plot(cos_values, puntajes, 'b-', linewidth=2, label='Puntaje = ((cos(θ)+1)/2) × 100')
    
    # Marcar puntos importantes
    puntos = [(-1, 0), (0, 50), (0.7, 85), (1, 100)]
    for cos, pts in puntos:
        ax.scatter(cos, pts, color='red', s=100, zorder=5)
        ax.annotate(f'cos={cos} → {pts}%', (cos, pts), 
                   xytext=(10, 10), textcoords='offset points', fontsize=10)
    
    # Zonas de color
    ax.axhspan(0, 50, alpha=0.2, color='red', label='Pose muy diferente')
    ax.axhspan(50, 70, alpha=0.2, color='orange', label='Pose mejorable')
    ax.axhspan(70, 100, alpha=0.2, color='green', label='Pose correcta (>70%)')
    
    ax.axhline(y=70, color='green', linestyle='--', alpha=0.7, label='Umbral (70%)')
    
    ax.set_xlabel('Similitud del Coseno (cos θ)', fontsize=12)
    ax.set_ylabel('Puntaje (%)', fontsize=12)
    ax.set_title('Conversión de Similitud del Coseno a Puntaje', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-5, 105)
    
    plt.tight_layout()
    plt.savefig('output/demo_matematica/5_conversion_puntaje.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Guardado: output/demo_matematica/5_conversion_puntaje.png")


def main():
    print("\n" + "="*60)
    print(" DEMOSTRACIÓN DE FORMULACIÓN MATEMÁTICA")
    print(" Comparador de Posturas de Yoga con YOLO-Pose")
    print("="*60)
    
    print("\nGenerando visualizaciones...\n")
    
    # Ejecutar todas las demos
    demo_similitud_coseno()
    demo_normalizacion()
    demo_angulos_articulares()
    demo_esqueleto_keypoints()
    demo_conversion_puntaje()
    
    print("\n" + "="*60)
    print(" ✓ TODAS LAS IMÁGENES GENERADAS")
    print("="*60)
    print("\nArchivos guardados en: output/demo_matematica/")
    print("  1. 1_similitud_coseno.png")
    print("  2. 2_normalizacion.png")
    print("  3. 3_angulos_articulares.png")
    print("  4. 4_keypoints_coco.png")
    print("  5. 5_conversion_puntaje.png")
    print("\n¡Usa estas imágenes para tu PDF!")


if __name__ == "__main__":
    main()
