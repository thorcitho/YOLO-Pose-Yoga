"""
Configuración y constantes del proyecto
"""
import cv2

# Modelo YOLO a usar
MODEL_NAME = 'yolo11s-pose.pt'  # opciones: n, s, m, l, x (m = mejor balance precisión/velocidad)

# Umbral de similitud para considerar una pose como "correcta"
SIMILARITY_THRESHOLD = 0.7  # 70% de similitud

# Índices de keypoints COCO (17 puntos)
KEYPOINT_NAMES = [
    'nariz', 'ojo_izq', 'ojo_der', 'oreja_izq', 'oreja_der',
    'hombro_izq', 'hombro_der', 'codo_izq', 'codo_der',
    'muñeca_izq', 'muñeca_der', 'cadera_izq', 'cadera_der',
    'rodilla_izq', 'rodilla_der', 'tobillo_izq', 'tobillo_der'
]

# Definición de segmentos corporales (nombre, idx_inicio, idx_fin)
BODY_SEGMENTS = [
    ('Brazo izq superior', 5, 7),
    ('Brazo izq inferior', 7, 9),
    ('Brazo der superior', 6, 8),
    ('Brazo der inferior', 8, 10),
    ('Pierna izq superior', 11, 13),
    ('Pierna izq inferior', 13, 15),
    ('Pierna der superior', 12, 14),
    ('Pierna der inferior', 14, 16),
    ('Torso izquierdo', 5, 11),
    ('Torso derecho', 6, 12),
    ('Hombros', 5, 6),
    ('Caderas', 11, 12),
]

# Conexiones para visualización
SKELETON_CONNECTIONS = [
    (5, 7), (7, 9),   # Brazo izquierdo
    (6, 8), (8, 10),  # Brazo derecho
    (11, 13), (13, 15),  # Pierna izquierda
    (12, 14), (14, 16),  # Pierna derecha
    (5, 6),   # Hombros
    (11, 12), # Caderas
    (5, 11),  # Torso izquierdo
    (6, 12),  # Torso derecho
]

# Colores (BGR)
COLOR_GOOD = (0, 255, 0)      # Verde
COLOR_BAD = (0, 0, 255)       # Rojo
COLOR_NEUTRAL = (200, 200, 200)  # Gris
COLOR_KEYPOINT = (255, 255, 0)   # Amarillo
COLOR_TEXT_BG = (0, 0, 0)        # Negro

# Configuración de video
FPS_OUTPUT = 20
CODEC = 'mp4v'

# Configuración de visualización
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1.5
FONT_THICKNESS = 3
LINE_THICKNESS = 3
KEYPOINT_RADIUS = 5
