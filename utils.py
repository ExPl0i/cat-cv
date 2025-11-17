"""
utils.py - Utility functions for image processing and folder handling

Provides functions for loading images, drawing bounding boxes, and scanning folders.
"""

from typing import List, Tuple, Optional
from pathlib import Path
import cv2
import numpy as np
from detector import Detection


def scan_folder(folder_path: str) -> List[Path]:
    """
    Scan folder for image files.
    
    Args:
        folder_path: Path to folder containing images
    
    Returns:
        Sorted list of image file paths
    """
    folder = Path(folder_path)
    if not folder.is_dir():
        raise ValueError(f"Not a directory: {folder_path}")
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    images = []
    
    for ext in image_extensions:
        images.extend(folder.glob(f'*{ext}'))
        images.extend(folder.glob(f'*{ext.upper()}'))
    
    # Remove duplicates and sort
    images = sorted(set(images))
    
    if not images:
        raise ValueError(f"No images found in {folder_path}")
    
    return images


def load_image(image_path: Path) -> Optional[np.ndarray]:
    """
    Load image from file.
    
    Args:
        image_path: Path to image file
    
    Returns:
        Image as numpy array (BGR format) or None if failed
    """
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Warning: Could not read image {image_path}")
            return None
        return image
    except Exception as e:
        print(f"Error loading {image_path}: {e}")
        return None


def draw_detections(image: np.ndarray, detections: List[Detection], 
                   thickness: int = 2, font_scale: float = 0.7) -> np.ndarray:
    """
    Draw bounding boxes and labels on image.
    
    Args:
        image: Input image (BGR format)
        detections: List of Detection objects
        thickness: Line thickness for boxes
        font_scale: Font size scale
    
    Returns:
        Image with drawn detections
    """
    output_image = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    for detection in detections:
        x1, y1, x2, y2 = int(detection.x1), int(detection.y1), int(detection.x2), int(detection.y2)
        conf = detection.confidence
        
        # Draw bounding box (green for cat)
        color = (0, 255, 0)  # BGR: Green
        cv2.rectangle(output_image, (x1, y1), (x2, y2), color, thickness)
        
        # Prepare label
        label = f"{detection.class_name}: {conf:.2f}"
        
        # Get text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, thickness
        )
        
        # Draw background rectangle for text
        cv2.rectangle(
            output_image,
            (x1, y1 - text_height - baseline - 4),
            (x1 + text_width, y1),
            color,
            -1
        )
        
        # Put text
        cv2.putText(
            output_image,
            label,
            (x1, y1 - baseline - 2),
            font,
            font_scale,
            (0, 0, 0),  # Black text
            thickness
        )
    
    return output_image


def draw_statistics(image: np.ndarray, stats: str, 
                   thickness: int = 1, font_scale: float = 0.6) -> np.ndarray:
    """
    Draw statistics text on image.
    
    Args:
        image: Input image
        stats: Statistics string
        thickness: Line thickness
        font_scale: Font size scale
    
    Returns:
        Image with statistics drawn
    """
    output_image = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    height = output_image.shape[0]
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(
        stats, font, font_scale, thickness
    )
    
    # Draw background
    cv2.rectangle(
        output_image,
        (5, height - text_height - baseline - 10),
        (15 + text_width, height - 5),
        (255, 255, 255),  # White background
        -1
    )
    
    # Draw text
    cv2.putText(
        output_image,
        stats,
        (10, height - baseline - 5),
        font,
        font_scale,
        (0, 0, 0),  # Black text
        thickness
    )
    
    return output_image


def save_image(image: np.ndarray, output_path: Path) -> None:
    """
    Save image to file.
    
    Args:
        image: Image array to save
        output_path: Path where to save the image
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(output_path), image)
    if not success:
        raise IOError(f"Failed to save image to {output_path}")


def resize_image_for_display(image: np.ndarray, max_width: int = 1200, 
                            max_height: int = 800) -> np.ndarray:
    """
    Resize image to fit display window if needed.
    
    Args:
        image: Input image
        max_width: Maximum width
        max_height: Maximum height
    
    Returns:
        Resized image
    """
    height, width = image.shape[:2]
    
    if width <= max_width and height <= max_height:
        return image
    
    scale = min(max_width / width, max_height / height)
    new_width = int(width * scale)
    new_height = int(height * scale)
    
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
