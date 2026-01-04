"""
Funciones para visualización de poses y comparaciones
"""
import cv2
import numpy as np
from config import *
from utils import get_segment_name


def draw_skeleton(image, keypoints, color=COLOR_NEUTRAL, draw_points=True):
    """
    Dibuja el esqueleto en una imagen.
    
    Args:
        image: imagen donde dibujar
        keypoints: array de keypoints
        color: color de las líneas
        draw_points: si dibujar los puntos clave
    """
    img_copy = image.copy()
    
    # Dibujar conexiones
    for idx1, idx2 in SKELETON_CONNECTIONS:
        if keypoints[idx1, 0] > 0 and keypoints[idx2, 0] > 0:
            pt1 = (int(keypoints[idx1, 0]), int(keypoints[idx1, 1]))
            pt2 = (int(keypoints[idx2, 0]), int(keypoints[idx2, 1]))
            cv2.line(img_copy, pt1, pt2, color, LINE_THICKNESS)
    
    # Dibujar keypoints
    if draw_points:
        for i in range(len(keypoints)):
            if keypoints[i, 0] > 0:
                pt = (int(keypoints[i, 0]), int(keypoints[i, 1]))
                cv2.circle(img_copy, pt, KEYPOINT_RADIUS, COLOR_KEYPOINT, -1)
    
    return img_copy


def draw_pose_comparison(image, keypoints, similarities, threshold=SIMILARITY_THRESHOLD):
    """
    Dibuja el esqueleto con colores según similitud.
    Verde: buena similitud (> threshold)
    Rojo: mala similitud (<= threshold)
    Azul: segmento detectado pero sin datos de referencia para comparar
    """
    img_copy = image.copy()
    
    # Dibujar conexiones con colores según similitud
    for idx1, idx2 in SKELETON_CONNECTIONS:
        if keypoints[idx1, 0] > 0 and keypoints[idx2, 0] > 0:
            pt1 = (int(keypoints[idx1, 0]), int(keypoints[idx1, 1]))
            pt2 = (int(keypoints[idx2, 0]), int(keypoints[idx2, 1]))
            
            # Buscar similitud del segmento
            segment_name = get_segment_name(idx1, idx2)
            
            if segment_name and segment_name in similarities:
                sim = similarities[segment_name]
                # Convertir similitud de [-1,1] a [0,1]
                sim_normalized = (sim + 1) / 2
                color = COLOR_GOOD if sim_normalized > threshold else COLOR_BAD
            else:
                # Segmento visible pero sin referencia para comparar (azul)
                color = (255, 150, 0)  # Azul claro - sin datos de referencia
            
            cv2.line(img_copy, pt1, pt2, color, LINE_THICKNESS)
    
    # Dibujar keypoints
    for i in range(len(keypoints)):
        if keypoints[i, 0] > 0:
            pt = (int(keypoints[i, 0]), int(keypoints[i, 1]))
            cv2.circle(img_copy, pt, KEYPOINT_RADIUS, COLOR_KEYPOINT, -1)
    
    return img_copy


def draw_score(image, score):
    """
    Dibuja el puntaje en la imagen.
    """
    # Determinar color del texto según puntaje
    if score > 80:
        text_color = COLOR_GOOD
        message = "¡Excelente!"
    elif score > 60:
        text_color = (0, 165, 255)  # Naranja
        message = "Bien"
    else:
        text_color = COLOR_BAD
        message = "Mejorar"
    
    # Dibujar fondo para el texto
    text = f'Puntaje: {score:.1f}%'
    (text_width, text_height), _ = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)
    cv2.rectangle(image, (20, 20), (40 + text_width, 60 + text_height), COLOR_TEXT_BG, -1)
    
    # Dibujar texto principal
    cv2.putText(image, text, (30, 50), FONT, FONT_SCALE, text_color, FONT_THICKNESS - 1)
    
    # Dibujar mensaje
    cv2.putText(image, message, (30, 90), FONT, 0.8, text_color, 2)
    
    return image


def draw_feedback(image, feedback_messages, start_y=130):
    """
    Dibuja los mensajes de feedback en la imagen.
    
    Args:
        image: imagen donde dibujar
        feedback_messages: lista de mensajes de corrección
        start_y: posición Y inicial
    """
    y_offset = start_y
    
    for msg in feedback_messages[:4]:  # Máximo 4 mensajes para no saturar
        # Fondo para el texto
        (text_width, text_height), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(image, (20, y_offset - 20), (40 + text_width, y_offset + 5), COLOR_TEXT_BG, -1)
        
        # Texto
        color = COLOR_GOOD if '✅' in msg else (0, 165, 255)  # Verde si es excelente, naranja si es corrección
        cv2.putText(image, msg, (30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y_offset += 30
    
    return image


def draw_angles(image, angles, keypoints):
    """
    Dibuja los ángulos de las articulaciones cerca de cada punto.
    
    Args:
        image: imagen donde dibujar
        angles: diccionario de ángulos
        keypoints: keypoints para posicionar el texto
    """
    # Mapeo de nombres de ángulos a índices de keypoints
    angle_positions = {
        'Codo Izq': 7,
        'Codo Der': 8,
        'Rodilla Izq': 13,
        'Rodilla Der': 14,
        'Hombro Izq': 5,
        'Hombro Der': 6,
        'Cadera Izq': 11,
        'Cadera Der': 12,
    }
    
    for name, angle in angles.items():
        if name in angle_positions:
            idx = angle_positions[name]
            if keypoints[idx, 0] > 0:
                x = int(keypoints[idx, 0]) + 10
                y = int(keypoints[idx, 1]) - 10
                
                # Fondo pequeño
                text = f'{angle:.0f}'
                cv2.rectangle(image, (x-2, y-15), (x+35, y+5), COLOR_TEXT_BG, -1)
                cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return image


def draw_no_detection(image):
    """
    Dibuja mensaje cuando no se detecta persona.
    """
    cv2.putText(image, 'No se detecta persona', (30, 50),
                FONT, 1, COLOR_BAD, 2)
    return image
