"""
Funciones matemáticas para normalización y cálculo de similitud
"""
import numpy as np
from config import BODY_SEGMENTS


def normalize_keypoints(keypoints):
    """
    Normaliza keypoints para ajustar escala y posición.
    
    Args:
        keypoints: array (17, 2) con coordenadas x, y
        
    Returns:
        keypoints normalizados
    """
    # Verificar que keypoints no sea None o vacío
    if keypoints is None or len(keypoints) == 0:
        return keypoints
    
    # Crear copia para trabajar
    normalized = keypoints.copy().astype(np.float64)
    
    # Filtrar keypoints válidos (coordenada x > 0 y no NaN)
    valid_mask = (keypoints[:, 0] > 0) & ~np.isnan(keypoints[:, 0]) & ~np.isnan(keypoints[:, 1])
    valid_kpts = keypoints[valid_mask]
    
    if len(valid_kpts) == 0:
        return keypoints
    
    # 1. Centrar en el origen (restar el centroide)
    centroid = np.mean(valid_kpts, axis=0)
    if np.any(np.isnan(centroid)):
        return keypoints
    
    normalized[:, :2] -= centroid
    
    # 2. Escalar según distancia máxima desde el centro
    distances = np.linalg.norm(normalized[:, :2], axis=1)
    valid_distances = distances[valid_mask & (distances > 0) & ~np.isnan(distances)]
    
    if len(valid_distances) == 0:
        max_dist = 1.0
    else:
        max_dist = np.max(valid_distances)
        if max_dist == 0 or np.isnan(max_dist):
            max_dist = 1.0
    
    normalized[:, :2] /= max_dist
    
    return normalized


def calculate_cosine_similarity(v1, v2):
    """
    Calcula similitud del coseno entre dos vectores.
    
    Fórmula: cos(θ) = (A·B) / (||A|| * ||B||)
    
    Args:
        v1, v2: vectores numpy
        
    Returns:
        Similitud entre -1 y 1 (1 = idéntico, -1 = opuesto, 0 = perpendicular)
    """
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    
    if norm_v1 == 0 or norm_v2 == 0:
        return 0
    
    return dot_product / (norm_v1 * norm_v2)


def calculate_angle(p1, p2, p3):
    """
    Calcula el ángulo en el punto p2 formado por p1-p2-p3.
    
    Usa trigonometría: ángulo = arccos((BA · BC) / (||BA|| * ||BC||))
    
    Args:
        p1, p2, p3: puntos (x, y) que forman el ángulo
        
    Returns:
        ángulo en grados (0-180)
    """
    # Crear vectores desde p2
    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
    
    # Calcular magnitudes
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    
    if norm_v1 == 0 or norm_v2 == 0:
        return 0
    
    # Producto punto
    dot = np.dot(v1, v2)
    
    # Calcular coseno y limitar a [-1, 1] para evitar errores numéricos
    cos_angle = dot / (norm_v1 * norm_v2)
    cos_angle = np.clip(cos_angle, -1, 1)
    
    # Convertir a grados
    angle = np.arccos(cos_angle) * (180 / np.pi)
    
    return angle


def calculate_joint_angles(keypoints):
    """
    Calcula los ángulos de las articulaciones principales.
    
    Args:
        keypoints: array de keypoints
        
    Returns:
        diccionario con ángulos de cada articulación
    """
    angles = {}
    
    # Definir articulaciones: (nombre, punto1, punto_central, punto2)
    joints = [
        ('Codo Izq', 5, 7, 9),       # hombro-codo-muñeca
        ('Codo Der', 6, 8, 10),
        ('Rodilla Izq', 11, 13, 15), # cadera-rodilla-tobillo
        ('Rodilla Der', 12, 14, 16),
        ('Hombro Izq', 7, 5, 11),    # codo-hombro-cadera
        ('Hombro Der', 8, 6, 12),
        ('Cadera Izq', 5, 11, 13),   # hombro-cadera-rodilla
        ('Cadera Der', 6, 12, 14),
    ]
    
    for name, idx1, idx2, idx3 in joints:
        # Verificar que los 3 puntos sean válidos
        if (keypoints[idx1, 0] > 0 and keypoints[idx2, 0] > 0 and keypoints[idx3, 0] > 0):
            angle = calculate_angle(
                keypoints[idx1, :2],
                keypoints[idx2, :2],
                keypoints[idx3, :2]
            )
            angles[name] = angle
    
    return angles


def compare_poses(kpts_ref, kpts_user):
    """
    Compara dos poses usando similitud del coseno por segmentos corporales.
    
    Args:
        kpts_ref: keypoints de referencia normalizados
        kpts_user: keypoints del usuario normalizados
        
    Returns:
        tuple: (puntaje_total, diccionario_similitudes)
    """
    similarities = {}
    valid_count = 0
    total_similarity = 0
    
    for name, idx1, idx2 in BODY_SEGMENTS:
        # Crear vectores de los segmentos
        vec_ref = kpts_ref[idx2, :2] - kpts_ref[idx1, :2]
        vec_user = kpts_user[idx2, :2] - kpts_user[idx1, :2]
        
        # Verificar que ambos keypoints sean válidos
        if (kpts_ref[idx1, 0] > 0 and kpts_ref[idx2, 0] > 0 and 
            kpts_user[idx1, 0] > 0 and kpts_user[idx2, 0] > 0):
            
            sim = calculate_cosine_similarity(vec_ref, vec_user)
            similarities[name] = sim
            total_similarity += sim
            valid_count += 1
    
    # Calcular puntaje promedio (0-100)
    if valid_count > 0:
        avg_similarity = total_similarity / valid_count
        # Convertir de [-1, 1] a [0, 100]
        score = ((avg_similarity + 1) / 2) * 100
    else:
        score = 0
    
    return score, similarities


def generate_feedback(similarities, threshold=0.7):
    """
    Genera feedback textual basado en las similitudes.
    
    Args:
        similarities: diccionario de similitudes por segmento
        threshold: umbral para considerar correcto (0-1)
        
    Returns:
        lista de mensajes de corrección
    """
    feedback = []
    
    # Mapeo de segmentos a mensajes de corrección
    corrections = {
        'Brazo izq superior': '⬆️ Ajusta brazo izquierdo',
        'Brazo izq inferior': '🔄 Ajusta antebrazo izquierdo',
        'Brazo der superior': '⬆️ Ajusta brazo derecho',
        'Brazo der inferior': '🔄 Ajusta antebrazo derecho',
        'Pierna izq superior': '🦵 Ajusta muslo izquierdo',
        'Pierna izq inferior': '🦶 Ajusta pantorrilla izquierda',
        'Pierna der superior': '🦵 Ajusta muslo derecho',
        'Pierna der inferior': '🦶 Ajusta pantorrilla derecha',
        'Torso izquierdo': '🧍 Ajusta postura del torso',
        'Torso derecho': '🧍 Ajusta postura del torso',
    }
    
    for segment, sim in similarities.items():
        # Convertir similitud de [-1,1] a [0,1]
        sim_normalized = (sim + 1) / 2
        
        if sim_normalized <= threshold and segment in corrections:
            # Evitar duplicados de torso
            msg = corrections[segment]
            if msg not in feedback:
                feedback.append(msg)
    
    if not feedback:
        feedback.append('✅ ¡Excelente postura!')
    
    return feedback


def get_segment_name(idx1, idx2):
    """
    Obtiene el nombre de un segmento dados sus índices.
    """
    for name, i1, i2 in BODY_SEGMENTS:
        if (i1 == idx1 and i2 == idx2) or (i1 == idx2 and i2 == idx1):
            return name
    return None
