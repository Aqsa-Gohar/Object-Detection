import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from ultralytics import YOLO
import threading
import os
import sys
import traceback
import json
import glob
import datetime
import psutil
import time

# Try to import ttkbootstrap for a modern look
try:
    import ttkbootstrap as tb
    THEME_AVAILABLE = True
except ImportError:
    THEME_AVAILABLE = False

# Try to import tkinterdnd2 for drag-and-drop
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    DND_AVAILABLE = True
except ImportError:
    DND_AVAILABLE = False

APP_TITLE = "AI Object Detection"
APP_LOGO = None  # You can set a path to a logo image here
APP_VERSION = "1.0.0"
HELP_TEXT = (
    "1. Select a YOLOv11 model from the dropdown.\n"
    "2. Adjust the confidence/background detection as needed.\n"
    "3. Click 'Browse Image' or drag-and-drop an image.\n"
    "4. Click 'Detect Objects' to run detection.\n"
    "5. Click 'Save Result' to save the output.\n"
    "6. Use 'Clear' to reset the app.\n"
    "\nFor best results, use a low confidence threshold and enable background detection."
)

class ObjectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1200x800")
        self.root.minsize(900, 600)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        
        # Initialize variables
        self.current_image = None
        self.processed_image = None
        self.is_processing = False
        self.confidence_threshold = 0.05
        self.enable_background_detection = True
        self.models = {}
        self.current_model = "YOLO11x"
        self.photo = None
        self.zoom_level = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self._drag_data = None
        self.last_image_path = None
        self.imgsz = 1280  # Default to high resolution for accuracy
        
        # Main style
        if THEME_AVAILABLE:
            self.style = tb.Style("flatly")
        else:
            self.style = ttk.Style()
        
        self.create_widgets()
        self.load_models()
        
        # Bind zoom/pan events
        self.image_canvas.bind('<MouseWheel>', self.on_zoom)
        self.image_canvas.bind('<Button-4>', self.on_zoom)  # Linux scroll up
        self.image_canvas.bind('<Button-5>', self.on_zoom)  # Linux scroll down
        self.image_canvas.bind('<ButtonPress-1>', self.on_pan_start)
        self.image_canvas.bind('<B1-Motion>', self.on_pan_move)
        self.image_canvas.bind('<Double-Button-1>', self.on_zoom_reset)
        
    def create_widgets(self):
        # Top branding
        top_frame = ttk.Frame(self.root)
        top_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        top_frame.columnconfigure(1, weight=1)
        if APP_LOGO and os.path.exists(APP_LOGO):
            logo_img = Image.open(APP_LOGO).resize((48, 48))
            self.logo_photo = ImageTk.PhotoImage(logo_img)
            logo_label = ttk.Label(top_frame, image=self.logo_photo)
            logo_label.grid(row=0, column=0, padx=(10, 5))
        title_label = ttk.Label(top_frame, text=APP_TITLE, font=("Segoe UI", 20, "bold"))
        title_label.grid(row=0, column=1, sticky="w", padx=(5, 0))
        help_btn = ttk.Button(top_frame, text="?", width=3, command=self.show_help)
        help_btn.grid(row=0, column=2, padx=5)
        about_btn = ttk.Button(top_frame, text="i", width=3, command=self.show_about)
        about_btn.grid(row=0, column=3, padx=5)
        settings_btn = ttk.Button(top_frame, text="⚙", width=3, command=self.show_settings)
        settings_btn.grid(row=0, column=4, padx=5)
        # Theme dropdown (quick access)
        self.theme_var = tk.StringVar(value=self.get_config("theme", "flatly"))
        theme_list = ["flatly", "darkly", "cyborg", "superhero", "journal", "solar", "minty", "pulse", "united", "morph", "litera"]
        if THEME_AVAILABLE:
            theme_menu = ttk.OptionMenu(top_frame, self.theme_var, self.theme_var.get(), *theme_list, command=self.on_theme_change)
            theme_menu.grid(row=0, column=5, padx=5)
        
        # Main layout
        main_frame = ttk.Frame(self.root)
        main_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        main_frame.grid_rowconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)
        
        # Left controls
        left_panel = ttk.Frame(main_frame)
        left_panel.grid(row=0, column=0, sticky="nsw", padx=(0, 20))
        
        # Model selection
        ttk.Label(left_panel, text="Select Model:").pack(anchor="w", pady=(0, 5))
        self.model_var = tk.StringVar(value=self.current_model)
        self.model_dropdown = ttk.Combobox(left_panel, textvariable=self.model_var, 
                                    values=self.get_model_list(), state="readonly")
        self.model_dropdown.pack(fill=tk.X, pady=(0, 10))
        self.model_dropdown.bind("<<ComboboxSelected>>", self.on_model_change)
        self.model_dropdown_tooltip = CreateToolTip(self.model_dropdown, "Choose a YOLOv11 or custom model. Larger models (l, x) are more accurate.")
        ttk.Button(left_panel, text="Load Model (.pt)", command=self.load_custom_model).pack(fill=tk.X, pady=3)
        # Image size selection
        ttk.Label(left_panel, text="Detection Image Size:").pack(anchor="w", pady=(10, 0))
        self.imgsz_var = tk.IntVar(value=self.imgsz)
        imgsz_menu = ttk.OptionMenu(left_panel, self.imgsz_var, self.imgsz, 640, 960, 1280, command=self.on_imgsz_change)
        imgsz_menu.pack(fill=tk.X, pady=(0, 10))
        CreateToolTip(imgsz_menu, "Higher = more accurate, slower. Lower = faster, less accurate.")
        # Accuracy tip
        ttk.Label(left_panel, text="Tip: Use YOLO11x + 1280px for best accuracy.", foreground="#228B22").pack(anchor="w", pady=(0, 10))
        
        # Confidence threshold
        ttk.Label(left_panel, text="Confidence Threshold:").pack(anchor="w", pady=(10, 5))
        self.confidence_var = tk.DoubleVar(value=self.confidence_threshold)
        self.confidence_scale = ttk.Scale(left_panel, from_=0.01, to=0.9, 
                                   variable=self.confidence_var, orient=tk.HORIZONTAL,
                                   command=self.on_confidence_change)
        self.confidence_scale.pack(fill=tk.X, pady=(0, 5))
        self.confidence_scale.bind('<ButtonRelease-1>', self.on_confidence_release)
        self.confidence_label = ttk.Label(left_panel, text=f"Current: {self.confidence_threshold:.2f}")
        self.confidence_label.pack(anchor="w", pady=(0, 10))
        self.confidence_scale_tooltip = CreateToolTip(self.confidence_scale, "Lower = more sensitive, higher = more precise.")
        
        # Background detection
        self.background_var = tk.BooleanVar(value=self.enable_background_detection)
        bg_check = ttk.Checkbutton(left_panel, text="Enhanced Background Detection",
                       variable=self.background_var,
                       command=self.on_background_toggle)
        bg_check.pack(fill=tk.X, pady=5)
        self.bg_check_tooltip = CreateToolTip(bg_check, "Enable for more background/overlapping objects.")
        
        # Buttons
        btn_frame = ttk.Frame(left_panel)
        btn_frame.pack(fill=tk.X, pady=(15, 0))
        ttk.Button(btn_frame, text="Browse Image", command=self.browse_image).pack(fill=tk.X, pady=3)
        ttk.Button(btn_frame, text="Detect Objects", command=self.detect_objects).pack(fill=tk.X, pady=3)
        ttk.Button(btn_frame, text="Save Result", command=self.save_result).pack(fill=tk.X, pady=3)
        ttk.Button(btn_frame, text="Export Results", command=self.export_results).pack(fill=tk.X, pady=3)
        ttk.Button(btn_frame, text="History", command=self.show_history).pack(fill=tk.X, pady=3)
        
        # Progress bar
        self.progress = ttk.Progressbar(left_panel, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=(20, 0))
        
        # Right image panel
        img_panel = ttk.Frame(main_frame, relief=tk.SUNKEN, borderwidth=2)
        img_panel.grid(row=0, column=1, sticky="nsew")
        main_frame.grid_columnconfigure(1, weight=1)
        main_frame.grid_rowconfigure(0, weight=1)
        img_panel.grid_rowconfigure(0, weight=1)
        img_panel.grid_columnconfigure(0, weight=1)
        self.image_canvas = tk.Canvas(img_panel, bg="#222", highlightthickness=0)
        self.image_canvas.grid(row=0, column=0, sticky="nsew")
        
        # Thumbnail gallery (horizontal scroll)
        thumb_frame = ttk.Frame(img_panel)
        thumb_frame.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.thumb_canvas = tk.Canvas(thumb_frame, height=70, bg="#222", highlightthickness=0)
        self.thumb_scroll = ttk.Scrollbar(thumb_frame, orient="horizontal", command=self.thumb_canvas.xview)
        self.thumb_canvas.configure(xscrollcommand=self.thumb_scroll.set)
        self.thumb_canvas.pack(side="top", fill="x", expand=True)
        self.thumb_scroll.pack(side="bottom", fill="x")
        self.thumb_inner = ttk.Frame(self.thumb_canvas)
        self.thumb_canvas.create_window((0, 0), window=self.thumb_inner, anchor="nw")
        self.thumb_inner.bind("<Configure>", lambda e: self.thumb_canvas.configure(scrollregion=self.thumb_canvas.bbox("all")))
        self.thumbnails = []  # List of (img_path, PhotoImage, Button)
        self.max_thumbs = 10
        self.load_recent_thumbnails()
        
        # Detection results table and class filter
        results_frame = ttk.Frame(img_panel)
        results_frame.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        # Table
        self.results_table = ttk.Treeview(results_frame, columns=("Class", "Confidence", "X1", "Y1", "X2", "Y2"), show="headings", height=4)
        for col in ("Class", "Confidence", "X1", "Y1", "X2", "Y2"):
            self.results_table.heading(col, text=col)
            self.results_table.column(col, width=80, anchor="center")
        self.results_table.pack(side="left", fill="x", expand=True)
        # Class filter
        self.class_filter_frame = ttk.Frame(results_frame)
        self.class_filter_frame.pack(side="left", padx=(10, 0))
        self.class_vars = {}  # class_name: tk.BooleanVar
        
        # Drag-and-drop support
        if DND_AVAILABLE:
            try:
                self.root.drop_target_register(DND_FILES)
                self.root.dnd_bind('<<Drop>>', self.on_drop)
                self.image_canvas.drop_target_register(DND_FILES)
                self.image_canvas.dnd_bind('<<Drop>>', self.on_drop)
            except Exception as e:
                print(f"Drag-and-drop not fully enabled: {e}")
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, anchor="w", relief=tk.SUNKEN, font=("Segoe UI", 10))
        status_bar.grid(row=2, column=0, columnspan=2, sticky="ew")
        
        # Animated loading overlay
        self.loading_overlay = tk.Toplevel(self.root)
        self.loading_overlay.withdraw()
        self.loading_overlay.overrideredirect(True)
        self.loading_overlay.attributes("-topmost", True)
        self.loading_label_overlay = ttk.Label(self.loading_overlay, text="Loading...", font=("Segoe UI", 16, "bold"))
        self.loading_label_overlay.pack(expand=True, fill="both", padx=40, pady=40)
    
    def on_drop(self, event):
        # Accept only the first file (for now)
        file_path = event.data.strip().split()[0].strip('{}')
        if os.path.isfile(file_path):
            self.load_image(file_path)
        else:
            self.set_status("Dropped item is not a file.")
    
    def set_status(self, msg):
        self.status_var.set(msg)
        self.root.update_idletasks()
    
    def show_help(self):
        messagebox.showinfo("Help & Instructions", HELP_TEXT)
    
    def clear_all(self):
        self.current_image = None
        self.processed_image = None
        self.photo = None
        self.image_canvas.delete("all")
        # Clear results table
        for row in self.results_table.get_children():
            self.results_table.delete(row)
        # Clear class filters
        for widget in self.class_filter_frame.winfo_children():
            widget.destroy()
        self.class_vars = {}
        # Clear recent images from config and gallery
        try:
            if os.path.exists("config.json"):
                with open("config.json", "r") as f:
                    config = json.load(f)
            else:
                config = {}
            if "recent_images" in config:
                del config["recent_images"]
            with open("config.json", "w") as f:
                json.dump(config, f, indent=2)
            self.update_thumbnails() # Refresh the gallery after clearing config
        except Exception as e:
            print(f"Error clearing recent images: {e}")
            self.log_error(f"Error clearing recent images: {e}")
        self.set_status("Cleared. Ready.")
        
    #Models Loading
    def load_models(self):
        try:
            self.progress.start()
            self.show_loading("Loading YOLOv11 models... Please wait")
            self.set_status("Loading YOLOv11 models... Please wait")
            self.root.update()
            self.models["YOLO11n"] = YOLO("yolo11n.pt")
            def load_other_models():
                try:
                    self.models["YOLO11s"] = YOLO("yolo11s.pt")
                    self.models["YOLO11m"] = YOLO("yolo11m.pt")
                    self.models["YOLO11l"] = YOLO("yolo11l.pt")
                    self.models["YOLO11x"] = YOLO("yolo11x.pt")
                    self.set_status("YOLOv11 models loaded successfully")
                except Exception as e:
                    error_msg = f"Error loading additional YOLOv11 models: {str(e)}"
                    print(error_msg)
                    self.set_status(error_msg)
                finally:
                    self.progress.stop()
                    self.hide_loading()
            threading.Thread(target=load_other_models, daemon=True).start()
            self.progress.stop()
            self.hide_loading()
            self.set_status("YOLOv11n loaded. Others loading in background.")
        except Exception as e:
            error_msg = f"Failed to load YOLOv11 models: {str(e)}\nPlease check your internet connection and try again."
            messagebox.showerror("Error", error_msg)
            self.set_status(error_msg)
            self.hide_loading()
            sys.exit(1)
    
    def on_model_change(self, event):
        self.current_model = self.model_var.get()
        self.set_status(f"Model set to {self.current_model}")
    
    def on_confidence_change(self, *args):
        self.confidence_threshold = self.confidence_var.get()
        self.confidence_label.config(text=f"Current: {self.confidence_threshold:.2f}")
    
    def on_confidence_release(self, event=None):
        if self.current_image is not None:
            self.detect_objects()
    
    def on_background_toggle(self):
        self.enable_background_detection = self.background_var.get()
        if self.current_image is not None:
            self.detect_objects()

    #Browse Images
    def browse_image(self):
        file_paths = filedialog.askopenfilenames(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )
        if file_paths:
            for file_path in file_paths:
                self.load_image(file_path)
    
    #Load Images
    def load_image(self, file_path):
        try:
            image = cv2.imread(file_path)
            if image is None:
                raise Exception("Failed to load image")
            max_size = 800
            height, width = image.shape[:2]
            if max(height, width) > max_size:
                scale = max_size / max(height, width)
                image = cv2.resize(image, (int(width * scale), int(height * scale)))
            self.current_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.display_image(self.current_image)
            self.set_status(f"Loaded image: {os.path.basename(file_path)}")
            self.add_to_gallery(file_path)
            self.last_image_path = file_path
        except Exception as e:
            error_msg = f"Error loading image: {str(e)}"
            messagebox.showerror("Error", error_msg)
            self.set_status(error_msg)
            self.log_error(error_msg)
    
    #Display Image
    def display_image(self, image):
        try:
            if image is None or image.size == 0:
                raise Exception("Invalid image data")
            height, width = image.shape[:2]
            # Apply zoom
            zoom = self.zoom_level
            disp_img = image
            if zoom != 1.0:
                disp_img = cv2.resize(image, (int(width * zoom), int(height * zoom)))
                height, width = disp_img.shape[:2]
            # Resize to fit canvas if needed (if zoom < 1)
            canvas_width = self.image_canvas.winfo_width() or 800
            canvas_height = self.image_canvas.winfo_height() or 600
            scale = min(canvas_width / width, canvas_height / height, 1.0)
            if scale < 1.0:
                disp_img = cv2.resize(disp_img, (int(width * scale), int(height * scale)))
                height, width = disp_img.shape[:2]
                zoom *= scale
            self.photo = ImageTk.PhotoImage(image=Image.fromarray(disp_img))
            self.image_canvas.delete("all")
            # Center and pan
            x = (canvas_width - width) // 2 + int(self.pan_x)
            y = (canvas_height - height) // 2 + int(self.pan_y)
            self.image_canvas.create_image(x, y, anchor=tk.NW, image=self.photo)
        except Exception as e:
            error_msg = f"Error displaying image: {str(e)}"
            messagebox.showerror("Error", error_msg)
            self.set_status(error_msg)

    #Detect Objects
    def detect_objects(self):
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            self.set_status("No image loaded.")
            return
        if self.is_processing:
            messagebox.showwarning("Warning", "Detection already in progress")
            self.set_status("Detection already in progress.")
            return
        def process():
            try:
                self.is_processing = True
                self.progress.start()
                self.show_loading("Detecting objects...")
                self.set_status("Processing image...")
                image = self.current_image.copy()
                if image is None or image.size == 0:
                    raise Exception("Invalid image data")
                detection_params = {
                    'conf': self.confidence_threshold,
                    'iou': 0.05 if self.enable_background_detection else 0.45,
                    'max_det': 300,
                    'agnostic_nms': True,
                    'verbose': False,
                    'imgsz': self.imgsz
                }
                start_time = time.time()
                results = self.models[self.current_model](image, **detection_params)
                elapsed = time.time() - start_time
                fps = 1.0 / elapsed if elapsed > 0 else 0
                mem = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
                if not results or len(results) == 0:
                    self.set_status(f"No objects detected. Time: {elapsed:.2f}s, Mem: {mem:.1f}MB")
                    self.update_results_table([])
                    self.update_class_filter([])
                    self.hide_loading()
                    return
                detections = []
                class_set = set()
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        try:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            conf = float(box.conf[0])
                            cls = int(box.cls[0])
                            class_name = result.names[cls]
                            label = f"{class_name} {conf:.2f}"
                            color = (0, int(255 * conf), 0)
                            # Only draw if class is enabled in filter (or filter not set yet)
                            if not self.class_vars or self.class_vars.get(class_name, tk.BooleanVar(value=True)).get():
                                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                                (label_width, label_height), _ = cv2.getTextSize(
                                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                                )
                                cv2.rectangle(
                                    image,
                                    (x1, y1 - label_height - 10),
                                    (x1 + label_width, y1),
                                    color,
                                    -1
                                )
                                cv2.putText(
                                    image,
                                    label,
                                    (x1, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (255, 255, 255),
                                    2
                                )
                            detections.append((class_name, conf, x1, y1, x2, y2))
                            class_set.add(class_name)
                        except Exception as e:
                            print(f"Error drawing box: {str(e)}")
                            self.log_error(f"Error drawing box: {str(e)}")
                            continue
                self.processed_image = image
                self.display_image(image)
                self.set_status(f"Detection completed. Time: {elapsed:.2f}s, FPS: {fps:.1f}, Mem: {mem:.1f}MB")
                self.update_results_table(detections)
                self.update_class_filter(sorted(class_set))
                # Log detection
                self.log_detection(self.last_image_path, [
                    {
                        "Class": d[0], "Confidence": d[1], "X1": d[2], "Y1": d[3], "X2": d[4], "Y2": d[5]
                    } for d in detections
                ])
                self.hide_loading()
            except Exception as e:
                error_msg = f"Detection failed: {str(e)}"
                messagebox.showerror("Error", error_msg)
                self.set_status(error_msg)
                self.hide_loading()
                self.log_error(error_msg)
            finally:
                self.is_processing = False
                self.progress.stop()
        threading.Thread(target=process, daemon=True).start()
    
    def save_result(self):
        if self.processed_image is None:
            messagebox.showwarning("Warning", "No processed image to save")
            self.set_status("No processed image to save.")
            return
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg")]
        )
        if file_path:
            Image.fromarray(self.processed_image).save(file_path)
            messagebox.showinfo("Success", "Image saved successfully")
            self.set_status(f"Image saved: {os.path.basename(file_path)}")
    
    def on_close(self):
        self.root.destroy()

    def add_to_gallery(self, file_path):
        # Add to config.json recent_images
        try:
            if os.path.exists("config.json"):
                with open("config.json", "r") as f:
                    config = json.load(f)
            else:
                config = {}
            recent = config.get("recent_images", [])
            if file_path in recent:
                recent.remove(file_path)
            recent.insert(0, file_path)
            recent = recent[:self.max_thumbs]
            config["recent_images"] = recent
            with open("config.json", "w") as f:
                json.dump(config, f, indent=2)
        except Exception as e:
            print(f"Error updating config.json: {e}")
        # Add thumbnail to gallery
        self.update_thumbnails()

    def load_recent_thumbnails(self):
        if os.path.exists("config.json"):
            try:
                with open("config.json", "r") as f:
                    config = json.load(f)
                recent = config.get("recent_images", [])
                for img_path in recent:
                    if os.path.exists(img_path):
                        self.add_thumbnail(img_path)
            except Exception as e:
                print(f"Error loading recent thumbnails: {e}")

    def update_thumbnails(self):
        # Clear old thumbnails
        for _, _, btn in self.thumbnails:
            btn.destroy()
        self.thumbnails.clear()
        if os.path.exists("config.json"):
            with open("config.json", "r") as f:
                config = json.load(f)
            recent = config.get("recent_images", [])
            for img_path in recent:
                if os.path.exists(img_path):
                    self.add_thumbnail(img_path)

    def add_thumbnail(self, img_path):
        try:
            img = Image.open(img_path)
            img.thumbnail((64, 64))
            thumb = ImageTk.PhotoImage(img)
            btn = ttk.Button(self.thumb_inner, image=thumb, command=lambda p=img_path: self.load_image(p))
            btn.image = thumb
            btn.pack(side="left", padx=4, pady=2)
            self.thumbnails.append((img_path, thumb, btn))
        except Exception as e:
            print(f"Error creating thumbnail for {img_path}: {e}")

    def update_results_table(self, detections):
        for row in self.results_table.get_children():
            self.results_table.delete(row)
        for det in detections:
            class_name, conf, x1, y1, x2, y2 = det
            self.results_table.insert("", "end", values=(class_name, f"{conf:.2f}", x1, y1, x2, y2))

    def update_class_filter(self, class_names):
        # Remove old checkboxes
        for widget in self.class_filter_frame.winfo_children():
            widget.destroy()
        self.class_vars = {}
        for cname in class_names:
            var = tk.BooleanVar(value=True)
            cb = ttk.Checkbutton(self.class_filter_frame, text=cname, variable=var, command=self.on_class_filter_change)
            cb.pack(anchor="w")
            self.class_vars[cname] = var

    def on_class_filter_change(self):
        # Redraw processed image with only selected classes
        if self.processed_image is None or not self.class_vars:
            return
        # Re-run detection on current image but only draw selected classes
        def redraw():
            try:
                image = self.current_image.copy()
                detection_params = {
                    'conf': self.confidence_threshold,
                    'iou': 0.05 if self.enable_background_detection else 0.45,
                    'max_det': 300,
                    'agnostic_nms': True,
                    'verbose': False
                }
                #Detection
                results = self.models[self.current_model](image, **detection_params)
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        try:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            conf = float(box.conf[0])
                            cls = int(box.cls[0])
                            class_name = result.names[cls]
                            label = f"{class_name} {conf:.2f}"
                            color = (0, int(255 * conf), 0)
                            if self.class_vars.get(class_name, tk.BooleanVar(value=True)).get():
                                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                                (label_width, label_height), _ = cv2.getTextSize(
                                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                                )
                                cv2.rectangle(
                                    image,
                                    (x1, y1 - label_height - 10),
                                    (x1 + label_width, y1),
                                    color,
                                    -1
                                )
                                cv2.putText(
                                    image,
                                    label,
                                    (x1, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (255, 255, 255),
                                    2
                                )
                        except Exception as e:
                            print(f"Error drawing box: {str(e)}")
                            continue
                self.display_image(image)
            except Exception as e:
                print(f"Error in class filter redraw: {e}")
        threading.Thread(target=redraw, daemon=True).start()

    def on_zoom(self, event):
        # Mouse wheel zoom
        if event.state & 0x0004 or hasattr(event, 'num') and event.num in (4, 5):  # Ctrl or Linux scroll
            if hasattr(event, 'delta') and event.delta:
                delta = event.delta
            elif hasattr(event, 'num'):
                delta = 120 if event.num == 4 else -120
            else:
                delta = 0
            if delta > 0:
                self.zoom_level = min(self.zoom_level * 1.1, 4.0)
            else:
                self.zoom_level = max(self.zoom_level / 1.1, 0.1)
            self.display_image(self.current_image if self.current_image is not None else self.processed_image)
        return "break"

    def on_pan_start(self, event):
        self._drag_data = (event.x, event.y, self.pan_x, self.pan_y)

    def on_pan_move(self, event):
        if self._drag_data:
            dx = event.x - self._drag_data[0]
            dy = event.y - self._drag_data[1]
            self.pan_x = self._drag_data[2] + dx
            self.pan_y = self._drag_data[3] + dy
            self.display_image(self.current_image if self.current_image is not None else self.processed_image)

    def on_zoom_reset(self, event):
        self.zoom_level = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.display_image(self.current_image if self.current_image is not None else self.processed_image)

    def show_about(self):
        messagebox.showinfo(
            "About",
            f"{APP_TITLE}\nVersion: {APP_VERSION}\n\nDeveloped with Ultralytics YOLOv11\nhttps://ultralytics.com\n\n© 2025 Your Name or Company"
        )

    def show_settings(self):
        win = tk.Toplevel(self.root)
        win.title("Settings")
        win.geometry("350x250")
        win.resizable(False, False)
        ttk.Label(win, text="Theme:").pack(anchor="w", padx=10, pady=(10, 0))
        theme_list = ["flatly", "darkly", "cyborg", "superhero", "journal", "solar", "minty", "pulse", "united", "morph", "litera"]
        theme_var = tk.StringVar(value=self.get_config("theme", "flatly"))
        theme_menu = ttk.OptionMenu(win, theme_var, theme_var.get(), *theme_list)
        theme_menu.pack(fill="x", padx=10, pady=5)
        ttk.Label(win, text="Language:").pack(anchor="w", padx=10, pady=(10, 0))
        lang_var = tk.StringVar(value=self.get_config("language", "en"))
        lang_menu = ttk.OptionMenu(win, lang_var, lang_var.get(), "en", "es", "fr", "de", "zh")
        lang_menu.pack(fill="x", padx=10, pady=5)
        def save_settings():
            self.set_config("theme", theme_var.get())
            self.set_config("language", lang_var.get())
            self.theme_var.set(theme_var.get())
            self.on_theme_change(theme_var.get())
            win.destroy()
        ttk.Button(win, text="Save", command=save_settings).pack(pady=20)

    def on_theme_change(self, theme):
        self.set_config("theme", theme)
        if THEME_AVAILABLE:
            self.style.theme_use(theme)
        self.set_status(f"Theme changed to {theme}")

    def get_config(self, key, default=None):
        if os.path.exists("config.json"):
            with open("config.json", "r") as f:
                config = json.load(f)
            return config.get(key, default)
        return default

    def set_config(self, key, value):
        config = {}
        if os.path.exists("config.json"):
            with open("config.json", "r") as f:
                config = json.load(f)
        config[key] = value
        with open("config.json", "w") as f:
            json.dump(config, f, indent=2)

    def show_loading(self, msg="Loading..."):
        self.loading_label_overlay.config(text=msg)
        self.loading_overlay.update_idletasks()
        self.loading_overlay.deiconify()
        self.loading_overlay.lift()
        self.loading_overlay.geometry(f"300x120+{self.root.winfo_rootx()+self.root.winfo_width()//2-150}+{self.root.winfo_rooty()+self.root.winfo_height()//2-60}")
        self.root.update()

    def hide_loading(self):
        self.loading_overlay.withdraw()

    def get_model_list(self):
        # Scan models/ for .pt files and add to dropdown
        model_files = ["YOLO11n", "YOLO11s", "YOLO11m", "YOLO11l", "YOLO11x"]
        custom_models = []
        if os.path.exists("models"):
            for pt in glob.glob("models/*.pt"):
                custom_models.append(os.path.basename(pt))
        return model_files + custom_models

    def load_custom_model(self):
        file_path = filedialog.askopenfilename(filetypes=[("YOLO Weights", "*.pt")])
        if file_path:
            model_name = os.path.basename(file_path)
            try:
                self.models[model_name] = YOLO(file_path)
                self.model_dropdown["values"] = list(self.model_dropdown["values"]) + [model_name]
                self.model_var.set(model_name)
                self.current_model = model_name
                self.set_status(f"Loaded custom model: {model_name}")
            except Exception as e:
                self.log_error(f"Error loading custom model: {e}")
                messagebox.showerror("Error", f"Failed to load model: {e}")

    def export_results(self):
        # Export current detection table as CSV or JSON
        if not self.results_table.get_children():
            messagebox.showwarning("Warning", "No detection results to export.")
            return
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("JSON files", "*.json")]
        )
        if not file_path:
            return
        rows = [self.results_table.item(i)["values"] for i in self.results_table.get_children()]
        try:
            if file_path.endswith(".csv"):
                import csv
                with open(file_path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["Class", "Confidence", "X1", "Y1", "X2", "Y2"])
                    writer.writerows(rows)
            else:
                import json
                with open(file_path, "w") as f:
                    json.dump([
                        {"Class": r[0], "Confidence": r[1], "X1": r[2], "Y1": r[3], "X2": r[4], "Y2": r[5]} for r in rows
                    ], f, indent=2)
            self.set_status(f"Exported results to {os.path.basename(file_path)}")
        except Exception as e:
            self.log_error(f"Error exporting results: {e}")
            messagebox.showerror("Error", f"Failed to export: {e}")

    def log_detection(self, image_path, detections):
        # Save detection to config.json history and logs/detections.log
        try:
            # config.json
            config_path = "config.json"
            if os.path.exists(config_path):
                with open(config_path, "r") as f:
                    config = json.load(f)
            else:
                config = {}
            history = config.get("detection_history", [])
            history.insert(0, {
                "timestamp": datetime.datetime.now().isoformat(),
                "image": image_path,
                "detections": detections
            })
            history = history[:100]
            config["detection_history"] = history
            with open(config_path, "w") as f:
                json.dump(config, f, indent=2)
            # logs/detections.log
            os.makedirs("logs", exist_ok=True)
            with open("logs/detections.log", "a") as f:
                f.write(json.dumps(history[0]) + "\n")
        except Exception as e:
            self.log_error(f"Error logging detection: {e}")

    def show_history(self):
        # Show detection history dialog
        import json
        win = tk.Toplevel(self.root)
        win.title("Detection History")
        win.geometry("700x400")
        tree = ttk.Treeview(win, columns=("Time", "Image", "#Objects"), show="headings")
        tree.heading("Time", text="Time")
        tree.heading("Image", text="Image")
        tree.heading("#Objects", text="#Objects")
        tree.pack(fill="both", expand=True)
        
        # Add a clear history button
        clear_btn = ttk.Button(win, text="Clear History", command=self.clear_detection_history)
        clear_btn.pack(pady=10)
        
        if os.path.exists("config.json"):
            with open("config.json", "r") as f:
                config = json.load(f)
            for entry in config.get("detection_history", []):
                tree.insert("", "end", values=(entry["timestamp"], os.path.basename(entry["image"]), len(entry["detections"])))
        def on_select(event):
            item = tree.selection()
            if item:
                idx = tree.index(item[0])
                with open("config.json", "r") as f:
                    config = json.load(f)
                entry = config.get("detection_history", [])[idx]
                self.load_image(entry["image"])
                self.update_results_table(entry["detections"])
        tree.bind("<<TreeviewSelect>>", on_select)

    def clear_detection_history(self):
        try:
            # Clear config.json history
            config_path = "config.json"
            if os.path.exists(config_path):
                with open(config_path, "r") as f:
                    config = json.load(f)
                config["detection_history"] = []
                with open(config_path, "w") as f:
                    json.dump(config, f, indent=2)
            
            # Clear logs/detections.log
            if os.path.exists("logs/detections.log"):
                os.remove("logs/detections.log")
            
            # Close and reopen history window if it's open
            for widget in self.root.winfo_children():
                if isinstance(widget, tk.Toplevel) and widget.title() == "Detection History":
                    widget.destroy()
                    break
            
            # Show success message
            self.set_status("Detection history cleared successfully.")
            messagebox.showinfo("Success", "Detection history has been cleared.")
            
        except Exception as e:
            error_msg = f"Error clearing detection history: {str(e)}"
            self.log_error(error_msg)
            messagebox.showerror("Error", error_msg)
            self.set_status("Failed to clear history.")

    def log_error(self, msg):
        os.makedirs("logs", exist_ok=True)
        with open("logs/error.log", "a") as f:
            f.write(f"[{datetime.datetime.now().isoformat()}] {msg}\n")

    def on_imgsz_change(self, val):
        self.imgsz = int(val)
        self.set_status(f"Detection image size set to {self.imgsz}")

# Tooltip helper
class CreateToolTip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tipwindow = None
        widget.bind("<Enter>", self.show_tip)
        widget.bind("<Leave>", self.hide_tip)
    def show_tip(self, event=None):
        if self.tipwindow or not self.text:
            return
        x, y, cx, cy = self.widget.bbox("insert") if hasattr(self.widget, 'bbox') else (0, 0, 0, 0)
        x = x + self.widget.winfo_rootx() + 25
        y = y + self.widget.winfo_rooty() + 20
        self.tipwindow = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        label = tk.Label(tw, text=self.text, justify=tk.LEFT,
                         background="#ffffe0", relief=tk.SOLID, borderwidth=1,
                         font=("tahoma", "8", "normal"))
        label.pack(ipadx=1)
    def hide_tip(self, event=None):
        tw = self.tipwindow
        self.tipwindow = None
        if tw:
            tw.destroy()

if __name__ == "__main__":
    if THEME_AVAILABLE:
        root = tb.Window(themename="flatly")
    else:
        root = tk.Tk()
    app = ObjectDetectionApp(root)
    root.mainloop() 