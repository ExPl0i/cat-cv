"""
detector.py - YOLO-based cat detection module

This module handles loading the YOLOv11-L model and performing
inference on images to detect cats.
"""

from typing import List, Tuple, Optional
import cv2
import numpy as np
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("ultralytics not installed. Run: pip install -r requirements.txt")


class Detection:
    """Represents a single detection result."""
    
    def __init__(self, bbox: Tuple[float, float, float, float], 
                 confidence: float, class_name: str = "cat"):
        """
        Args:
            bbox: (x1, y1, x2, y2) coordinates
            confidence: Detection confidence score (0-1)
            class_name: Detected class name
        """
        self.x1, self.y1, self.x2, self.y2 = bbox
        self.confidence = confidence
        self.class_name = class_name
    
    def __repr__(self) -> str:
        return f"Detection(cat, conf={self.confidence:.2f}, box=({self.x1:.0f},{self.y1:.0f})-({self.x2:.0f},{self.y2:.0f}))"


class CatDetector:
    """YOLOv11-L model for detecting cats in images."""
    
    def __init__(self, model_name: str = "yolo11l.pt", device: Optional[str] = None):
        """
        Initialize the detector with YOLOv11-L model.
        
        Args:
            model_name: YOLO model file (e.g., 'yolov11l.pt')
            device: Torch device ('cpu', 'cuda:0', etc.). Auto-detects if None.
        """
        self.model_name = model_name
        self.device = device or ('cuda:0' if self._has_cuda() else 'cpu')
        self.model: Optional[YOLO] = None
        self.cat_class_id: Optional[int] = None
    
    def _has_cuda(self) -> bool:
        """Check if CUDA is available."""
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False
    
    def load_model(self) -> None:
        """Load YOLOv11-L model and detect cat class ID."""
        print(f"Loading {self.model_name} on device: {self.device}...")
        try:
            self.model = YOLO(self.model_name)
            self.model.to(self.device)
            
            # Find cat class ID from model
            names = self.model.names
            self.cat_class_id = None
            for class_id, class_name in names.items():
                if class_name.lower() == 'cat':
                    self.cat_class_id = class_id
                    break
            
            if self.cat_class_id is None:
                print(f"Warning: 'cat' class not found. Available classes: {list(names.values())}")
                # Try to use class 16 which is typically 'cat' in COCO dataset
                self.cat_class_id = 15  # COCO dataset: 15 = cat
            
            print(f"✓ Model loaded successfully. Cat class ID: {self.cat_class_id}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Model file not found: {self.model_name}. "
                                  f"Download from https://github.com/ultralytics/assets/releases")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")
    
    def detect(self, image: np.ndarray, confidence_threshold: float = 0.5) -> List[Detection]:
        """
        Detect cats in an image.
        
        Args:
            image: Input image (BGR format from OpenCV)
            confidence_threshold: Minimum confidence score to keep detection
        
        Returns:
            List of Detection objects for cats only
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Convert BGR to RGB for YOLO
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Run inference
        results = self.model.predict(image_rgb, conf=confidence_threshold, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls.item())
                
                # Filter for cat class only
                if class_id == self.cat_class_id:
                    conf = float(box.conf.item())
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    detections.append(Detection((x1, y1, x2, y2), conf))
        
        return detections
    
    def get_model_info(self) -> str:
        """Get model information."""
        if self.model is None:
            return "Model not loaded"
        return f"Model: {self.model_name} | Device: {self.device} | Classes: {len(self.model.names)}"
