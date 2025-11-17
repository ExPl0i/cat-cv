"""
main.py - GUI application for cat detection using YOLOv11-L

Main entry point for the Tkinter-based GUI application.
Provides image folder selection, processing, and interactive browsing of results.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
from pathlib import Path
from typing import List, Optional
import threading
import traceback

from detector import CatDetector
from utils import scan_folder, load_image, draw_detections, draw_statistics, save_image, resize_image_for_display


class CatDetectionApp:
    """Main application class for cat detection GUI."""
    
    def __init__(self, root: tk.Tk):
        """Initialize the application."""
        self.root = root
        self.root.title("YOLOv11-L Cat Detection")
        self.root.geometry("1400x900")
        
        # Application state
        self.detector: Optional[CatDetector] = None
        self.image_files: List[Path] = []
        self.current_index: int = 0
        self.processed_images: List[tuple] = []  # (original, processed, detections_count)
        self.output_folder: Path = Path("output")
        self.confidence_threshold: float = 0.5
        
        # Setup UI
        self._setup_ui()
        self._load_model()
    
    def _setup_ui(self) -> None:
        """Set up the user interface."""
        # Main container
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Top control panel
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding=10)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Folder selection
        ttk.Button(control_frame, text="📁 Select Folder", 
                  command=self._select_folder).pack(side=tk.LEFT, padx=5)
        
        self.folder_label = ttk.Label(control_frame, text="No folder selected", 
                                      foreground="gray")
        self.folder_label.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)
        
        # Confidence threshold
        ttk.Label(control_frame, text="Confidence:").pack(side=tk.LEFT, padx=5)
        self.confidence_var = tk.DoubleVar(value=0.5)
        confidence_spin = ttk.Spinbox(control_frame, from_=0.1, to=0.99, increment=0.05,
                                      textvariable=self.confidence_var, width=5)
        confidence_spin.pack(side=tk.LEFT, padx=5)
        
        # Process button
        ttk.Button(control_frame, text="🔍 Process Images", 
                  command=self._process_images).pack(side=tk.LEFT, padx=5)
        
        # Save all button
        ttk.Button(control_frame, text="💾 Save All Results", 
                  command=self._save_all_results).pack(side=tk.LEFT, padx=5)
        
        # Main content area
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Image canvas
        canvas_frame = ttk.LabelFrame(content_frame, text="Preview", padding=5)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.canvas = tk.Label(canvas_frame, bg="gray20")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas_image = None
        
        # Navigation panel
        nav_frame = ttk.Frame(main_frame)
        nav_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(nav_frame, text="◀ Previous", 
                  command=self._previous_image).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(nav_frame, text="Next ▶", 
                  command=self._next_image).pack(side=tk.LEFT, padx=5)
        
        self.image_counter = ttk.Label(nav_frame, text="No images", foreground="gray")
        self.image_counter.pack(side=tk.LEFT, padx=20)
        
        self.status_label = ttk.Label(nav_frame, text="", foreground="blue")
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=20)
        
        # Status bar
        self.status_bar = ttk.Label(main_frame, text="Ready", relief=tk.SUNKEN)
        self.status_bar.pack(fill=tk.X)
    
    def _load_model(self) -> None:
        """Load YOLO model in background thread."""
        def load_async():
            try:
                self.detector = CatDetector(model_name="yolo11l.pt")
                self.detector.load_model()
                self._update_status("✓ Model loaded", "green")
            except Exception as e:
                error_msg = f"✗ Model load failed: {str(e)}"
                self._update_status(error_msg, "red")
                messagebox.showerror("Model Error", f"Failed to load YOLO model:\n\n{str(e)}")
        
        thread = threading.Thread(target=load_async, daemon=True)
        thread.start()
    
    def _select_folder(self) -> None:
        """Open folder selection dialog."""
        folder = filedialog.askdirectory(title="Select folder with images")
        if folder:
            try:
                self.image_files = scan_folder(folder)
                self.folder_label.config(text=folder, foreground="black")
                self.current_index = 0
                self.processed_images = []
                self._update_counter()
                self._update_status(f"Found {len(self.image_files)} images", "green")
            except ValueError as e:
                messagebox.showerror("Error", str(e))
    
    def _process_images(self) -> None:
        """Process all images in selected folder."""
        if not self.image_files:
            messagebox.showwarning("Warning", "No folder selected or no images found")
            return
        
        if self.detector is None:
            messagebox.showerror("Error", "Model not loaded yet")
            return
        
        # Disable button
        for widget in self.root.winfo_children():
            for child in widget.winfo_children():
                if isinstance(child, ttk.Button) and "Process" in str(child):
                    child.config(state=tk.DISABLED)
        
        def process_async():
            try:
                self.confidence_threshold = self.confidence_var.get()
                self.processed_images = []
                
                for idx, image_path in enumerate(self.image_files):
                    # Update progress
                    self.root.after(0, lambda i=idx: self._update_status(
                        f"Processing {i+1}/{len(self.image_files)}: {image_path.name}", "orange"
                    ))
                    
                    # Load and process image
                    image = load_image(image_path)
                    if image is None:
                        continue
                    
                    # Run detection
                    detections = self.detector.detect(image, self.confidence_threshold)
                    
                    # Draw detections
                    processed = draw_detections(image, detections)
                    
                    # Add statistics
                    stats = f"Cats: {len(detections)} | Image: {idx+1}/{len(self.image_files)}"
                    processed = draw_statistics(processed, stats)
                    
                    self.processed_images.append((image_path.name, processed, len(detections)))
                
                # Show results
                self.current_index = 0
                self._display_current_image()
                self._update_status(f"Processing complete! {len(self.processed_images)} images processed", "green")
                self._update_counter()
            
            except Exception as e:
                self.root.after(0, lambda: self._update_status(f"✗ Error: {str(e)}", "red"))
                self.root.after(0, lambda: messagebox.showerror("Processing Error", traceback.format_exc()))
            
            finally:
                # Re-enable button
                for widget in self.root.winfo_children():
                    for child in widget.winfo_children():
                        if isinstance(child, ttk.Button) and "Process" in str(child):
                            child.config(state=tk.NORMAL)
        
        thread = threading.Thread(target=process_async, daemon=True)
        thread.start()
    
    def _display_current_image(self) -> None:
        """Display current processed image."""
        if not self.processed_images or self.current_index < 0:
            return
        
        self.current_index = self.current_index % len(self.processed_images)
        
        _, processed_image, cat_count = self.processed_images[self.current_index]
        
        # Resize for display
        display_image = resize_image_for_display(processed_image)
        
        # Convert BGR to RGB for PIL
        display_image_rgb = cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB)
        
        # Convert to PhotoImage
        pil_image = Image.fromarray(display_image_rgb)
        photo = ImageTk.PhotoImage(pil_image)
        
        self.canvas.config(image=photo)
        self.canvas_image = photo
        
        self._update_counter()
    
    def _next_image(self) -> None:
        """Navigate to next image."""
        if self.processed_images:
            self.current_index = (self.current_index + 1) % len(self.processed_images)
            self._display_current_image()
    
    def _previous_image(self) -> None:
        """Navigate to previous image."""
        if self.processed_images:
            self.current_index = (self.current_index - 1) % len(self.processed_images)
            self._display_current_image()
    
    def _save_all_results(self) -> None:
        """Save all processed images to output folder."""
        if not self.processed_images:
            messagebox.showwarning("Warning", "No processed images to save")
            return
        
        def save_async():
            try:
                saved_count = 0
                for filename, processed_image, _ in self.processed_images:
                    output_path = self.output_folder / f"detected_{filename}"
                    save_image(processed_image, output_path)
                    saved_count += 1
                
                self.root.after(0, lambda: messagebox.showinfo(
                    "Success",
                    f"Saved {saved_count} images to:\n{self.output_folder.absolute()}"
                ))
                self.root.after(0, lambda: self._update_status(
                    f"Saved {saved_count} images to output/", "green"
                ))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Save Error", str(e)))
        
        thread = threading.Thread(target=save_async, daemon=True)
        thread.start()
    
    def _update_counter(self) -> None:
        """Update image counter label."""
        if self.processed_images:
            total = len(self.processed_images)
            current = self.current_index + 1
            _, _, cat_count = self.processed_images[self.current_index]
            self.image_counter.config(
                text=f"Image {current}/{total} | Cats found: {cat_count}",
                foreground="black"
            )
        else:
            self.image_counter.config(text="No processed images", foreground="gray")
    
    def _update_status(self, message: str, color: str = "black") -> None:
        """Update status bar message."""
        self.status_bar.config(text=message, foreground=color)


def main():
    """Main entry point."""
    root = tk.Tk()
    app = CatDetectionApp(root)
    root.mainloop()


if __name__ == "__main__":
    import cv2  # Import here for GUI app
    main()
