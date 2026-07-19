import sys
import os
import json
import random
import shutil
import cv2
import numpy as np

try:
    import albumentations as A
except ImportError:
    print("Please install the requirements: pip install -r requirements.txt")
    sys.exit(1)

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QSlider, QCheckBox, 
    QSpinBox, QGroupBox, QScrollArea, QMessageBox, QSplitter,
    QProgressDialog
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage

class AugCtrl(QWidget):
    changed = pyqtSignal()
    def __init__(self, name, key, aug_type, has_slider=True, s_min=0, s_max=100, s_default=50, s_label="", divisor=1.0, has_minmax=False, s_min_default=0):
        super().__init__()
        self.name = name
        self.key = key
        self.aug_type = aug_type
        self.divisor = divisor
        self.has_slider = has_slider
        self.has_minmax = has_minmax
        
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.cb = QCheckBox(name)
        self.cb.stateChanged.connect(self.changed.emit)
        layout.addWidget(self.cb)
        
        self.val_label = QLabel()
        if self.has_slider:
            slider_layout = QVBoxLayout()
            
            if self.has_minmax:
                self.slider_min = QSlider(Qt.Orientation.Horizontal)
                self.slider_min.setMinimum(s_min)
                self.slider_min.setMaximum(s_max)
                self.slider_min.setValue(s_min_default)
                self.slider_min.valueChanged.connect(self.update_label)
                slider_layout.addWidget(self.slider_min)
                
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setMinimum(s_min)
            self.slider.setMaximum(s_max)
            self.slider.setValue(s_default)
            self.slider.valueChanged.connect(self.update_label)
            slider_layout.addWidget(self.slider)
            
            layout.addLayout(slider_layout)
            layout.addWidget(self.val_label)
            self.s_label = s_label
            self.update_label()
            
        self.setLayout(layout)
        
    def update_label(self):
        if self.has_slider:
            if self.has_minmax:
                vmin = self.slider_min.value() / self.divisor
                vmax = self.slider.value() / self.divisor
                self.val_label.setText(f"{vmin} to {vmax} {self.s_label}")
            else:
                val = self.slider.value() / self.divisor
                self.val_label.setText(f"{val} {self.s_label}")
            self.changed.emit()

    def get_config(self):
        conf = {"enabled": self.cb.isChecked()}
        if self.has_slider:
            conf["value"] = self.slider.value()
            if self.has_minmax:
                conf["value_min"] = self.slider_min.value()
        return conf
        
    def set_config(self, conf):
        self.cb.setChecked(conf.get("enabled", False))
        if self.has_slider and "value" in conf:
            self.slider.setValue(conf["value"])
            if self.has_minmax and "value_min" in conf:
                self.slider_min.setValue(conf["value_min"])
            
    def get_value(self):
        if not self.has_slider:
            return None
        if self.has_minmax:
            return (self.slider_min.value() / self.divisor, self.slider.value() / self.divisor)
        return self.slider.value() / self.divisor


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Dataset Augmentation Tool")
        self.resize(1100, 750)
        
        self.input_dir = ""
        self.output_dir = ""
        self.preview_image_path = None
        self.preview_label_path = None
        self.original_img_data = None
        
        self.setup_ui()
        self.setup_augmentations()
        
    def setup_ui(self):
        main_widget = QWidget()
        main_layout = QHBoxLayout()
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)
        
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_panel.setLayout(left_layout)
        
        ds_group = QGroupBox("Dataset")
        ds_layout = QVBoxLayout()
        self.btn_input = QPushButton("Select Input YOLO Dataset")
        self.btn_input.clicked.connect(self.select_input)
        self.lbl_input = QLabel("Input: Not selected")
        self.lbl_input.setWordWrap(True)
        
        self.btn_output = QPushButton("Select Output Directory")
        self.btn_output.clicked.connect(self.select_output)
        self.lbl_output = QLabel("Output: Not selected")
        self.lbl_output.setWordWrap(True)
        
        ds_layout.addWidget(self.btn_input)
        ds_layout.addWidget(self.lbl_input)
        ds_layout.addWidget(self.btn_output)
        ds_layout.addWidget(self.lbl_output)
        ds_group.setLayout(ds_layout)
        left_layout.addWidget(ds_group)
        
        factor_group = QGroupBox("Settings")
        factor_layout = QHBoxLayout()
        factor_layout.addWidget(QLabel("Augmentation Factor (images per orig):"))
        self.spin_factor = QSpinBox()
        self.spin_factor.setMinimum(1)
        self.spin_factor.setMaximum(100)
        self.spin_factor.setValue(3)
        factor_layout.addWidget(self.spin_factor)
        factor_group.setLayout(factor_layout)
        left_layout.addWidget(factor_group)
        
        aug_group = QGroupBox("Augmentations")
        aug_layout = QVBoxLayout()
        
        self.color_group = QGroupBox("Color Group")
        self.color_layout = QVBoxLayout()
        self.color_group.setLayout(self.color_layout)
        
        self.dist_group = QGroupBox("Distortion Group")
        self.dist_layout = QVBoxLayout()
        self.dist_group.setLayout(self.dist_layout)
        
        aug_layout.addWidget(self.color_group)
        aug_layout.addWidget(self.dist_group)
        aug_group.setLayout(aug_layout)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(aug_group)
        left_layout.addWidget(scroll)
        
        btn_layout = QHBoxLayout()
        self.btn_save_conf = QPushButton("Save Config")
        self.btn_save_conf.clicked.connect(self.save_config)
        self.btn_load_conf = QPushButton("Load Config")
        self.btn_load_conf.clicked.connect(self.load_config)
        self.btn_generate = QPushButton("Generate Dataset")
        self.btn_generate.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self.btn_generate.clicked.connect(self.generate_dataset)
        
        btn_layout.addWidget(self.btn_save_conf)
        btn_layout.addWidget(self.btn_load_conf)
        btn_layout.addWidget(self.btn_generate)
        left_layout.addLayout(btn_layout)
        
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        right_panel.setLayout(right_layout)
        
        prev_controls = QHBoxLayout()
        self.btn_next_prev = QPushButton("Load Random Image")
        self.btn_next_prev.clicked.connect(self.load_random_preview)
        prev_controls.addWidget(self.btn_next_prev)
        
        self.btn_refresh_prev = QPushButton("Refresh Preview Augmentation")
        self.btn_refresh_prev.clicked.connect(self.update_preview)
        prev_controls.addWidget(self.btn_refresh_prev)
        
        self.btn_rotate_prev = QPushButton("Rotate Image 90°")
        self.btn_rotate_prev.clicked.connect(self.rotate_preview_image)
        prev_controls.addWidget(self.btn_rotate_prev)
        
        self.btn_flip_prev = QPushButton("Flip Horizontal")
        self.btn_flip_prev.clicked.connect(self.flip_preview_image)
        prev_controls.addWidget(self.btn_flip_prev)
        
        self.btn_save_fixed = QPushButton("Overwrite Image")
        self.btn_save_fixed.setStyleSheet("background-color: #f44336; color: white;")
        self.btn_save_fixed.clicked.connect(self.save_fixed_image)
        prev_controls.addWidget(self.btn_save_fixed)
        
        right_layout.addLayout(prev_controls)
        
        self.lbl_filename = QLabel("Filename: None")
        self.lbl_filename.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_filename.setStyleSheet("font-weight: bold; margin: 5px;")
        right_layout.addWidget(self.lbl_filename)
        
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        self.lbl_orig_img = QLabel("Original Image")
        self.lbl_orig_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_orig_img.setStyleSheet("background-color: #222;")
        splitter.addWidget(self.lbl_orig_img)
        
        self.lbl_aug_img = QLabel("Augmented Image")
        self.lbl_aug_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_aug_img.setStyleSheet("background-color: #222;")
        splitter.addWidget(self.lbl_aug_img)
        
        right_layout.addWidget(splitter)
        
        main_layout.addWidget(left_panel, 1)
        main_layout.addWidget(right_panel, 2)
        
    def setup_augmentations(self):
        self.augs = []
        self.add_aug(AugCtrl("Blur", "blur", "color", True, 1, 15, 5, "px", 1.0))
        self.add_aug(AugCtrl("Noise", "noise", "color", True, 1, 10, 5, "%", 1.0))
        self.add_aug(AugCtrl("Brightness", "brightness", "color", True, -100, 100, 20, "%", 100.0, has_minmax=True, s_min_default=-20))
        self.add_aug(AugCtrl("Contrast", "contrast", "color", True, -100, 100, 20, "%", 100.0, has_minmax=True, s_min_default=-20))
        self.add_aug(AugCtrl("Hue/Saturation", "hue_sat", "color", True, 5, 50, 20, "shift", 1.0))
        self.add_aug(AugCtrl("Grayscale", "gray", "color", False))
        
        self.add_aug(AugCtrl("Horizontal Flip", "hflip", "distortion", False))
        self.add_aug(AugCtrl("Vertical Flip", "vflip", "distortion", False))
        self.add_aug(AugCtrl("Rotate", "rotate", "distortion", True, 5, 180, 45, "deg", 1.0))
        self.add_aug(AugCtrl("Shear", "shear", "distortion", True, 5, 45, 15, "deg", 1.0))
        self.add_aug(AugCtrl("Zoom In (Crop)", "zoom", "distortion", True, 10, 50, 20, "%", 100.0))
        
    def add_aug(self, ctrl):
        self.augs.append(ctrl)
        ctrl.changed.connect(self.update_preview)
        if ctrl.aug_type == "color":
            self.color_layout.addWidget(ctrl)
        else:
            self.dist_layout.addWidget(ctrl)
            
    def select_input(self):
        d = QFileDialog.getExistingDirectory(self, "Select YOLO Dataset Root Directory")
        if d:
            self.input_dir = d
            self.lbl_input.setText(f"Input: {d}")
            self.load_random_preview()
            
    def select_output(self):
        d = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if d:
            self.output_dir = d
            self.lbl_output.setText(f"Output: {d}")

    def load_random_preview(self):
        if not self.input_dir:
            return
        
        train_img_dir = os.path.join(self.input_dir, "train", "images")
        train_lbl_dir = os.path.join(self.input_dir, "train", "labels")
        
        if not os.path.exists(train_img_dir):
            QMessageBox.warning(self, "Error", f"Could not find train/images in the selected dataset directory.")
            return
            
        images = [f for f in os.listdir(train_img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not images:
            QMessageBox.warning(self, "Error", "No images found in train directory.")
            return
            
        img_name = random.choice(images)
        self.preview_image_path = os.path.join(train_img_dir, img_name)
        self.lbl_filename.setText(f"Filename: {img_name}")
        
        base_name = os.path.splitext(img_name)[0]
        lbl_path = os.path.join(train_lbl_dir, base_name + ".txt")
        self.preview_label_path = lbl_path if os.path.exists(lbl_path) else None
        
        img = cv2.imread(self.preview_image_path, cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
        if img is None:
            return
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        polygons = []
        classes = []
        if self.preview_label_path:
            with open(self.preview_label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        c = int(parts[0])
                        pts = [float(v) for v in parts[1:]]
                        is_bbox = False
                        if len(pts) == 4:
                            xc, yc, bw, bh = pts
                            poly = [
                                (xc - bw/2, yc - bh/2),
                                (xc + bw/2, yc - bh/2),
                                (xc + bw/2, yc + bh/2),
                                (xc - bw/2, yc + bh/2)
                            ]
                            is_bbox = True
                        else:
                            poly = [(pts[i], pts[i+1]) for i in range(0, len(pts)-1, 2)]
                        polygons.append((poly, is_bbox))
                        classes.append(c)
                        
        self.original_img_data = (img, polygons, classes)
        self.display_image(img, polygons, classes, self.lbl_orig_img)
        self.update_preview()
        
    def rotate_preview_image(self):
        if self.original_img_data:
            img, polygons, classes = self.original_img_data
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            self.original_img_data = (img, polygons, classes)
            self.display_image(img, polygons, classes, self.lbl_orig_img)
            self.update_preview()
            
    def flip_preview_image(self):
        if self.original_img_data:
            img, polygons, classes = self.original_img_data
            img = cv2.flip(img, 1)
            self.original_img_data = (img, polygons, classes)
            self.display_image(img, polygons, classes, self.lbl_orig_img)
            self.update_preview()
            
    def save_fixed_image(self):
        if self.original_img_data and hasattr(self, 'preview_image_path'):
            img, _, _ = self.original_img_data
            bgr_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(self.preview_image_path, bgr_img)
            QMessageBox.information(self, "Success", "Image successfully overwritten and fixed on disk!")

    def get_albumentation_transform(self, aug_key, value, is_preview=False):
        # Extract max value if it's a range tuple, for single-value logic
        v_max = None
        v_min = None
        if value is not None:
            v_max = value[1] if isinstance(value, tuple) else value
            v_min = value[0] if isinstance(value, tuple) else -v_max
        
        if aug_key == "blur":
            v = max(3, int(v_max))
            if v % 2 == 0: v += 1
            if is_preview:
                return A.Blur(blur_limit=(v, v), p=1.0)
            return A.Blur(blur_limit=(3, v), p=1.0)
        elif aug_key == "noise":
            std = max(0.001, v_max / 100.0)
            if is_preview:
                return A.GaussNoise(std_range=(std, std + 0.0001), p=1.0)
            return A.GaussNoise(std_range=(0.0, std), p=1.0)
        elif aug_key == "brightness":
            if is_preview:
                return A.RandomBrightnessContrast(brightness_limit=(v_max, v_max + 0.001), contrast_limit=0, p=1.0)
            return A.RandomBrightnessContrast(brightness_limit=(v_min, v_max), contrast_limit=0, p=1.0)
        elif aug_key == "contrast":
            if is_preview:
                return A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=(v_max, v_max + 0.001), p=1.0)
            return A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=(v_min, v_max), p=1.0)
        elif aug_key == "hue_sat":
            v = int(v_max)
            if is_preview:
                return A.HueSaturationValue(hue_shift_limit=(v, v), sat_shift_limit=(v, v), val_shift_limit=(v, v), p=1.0)
            return A.HueSaturationValue(hue_shift_limit=v, sat_shift_limit=v, val_shift_limit=v, p=1.0)
        elif aug_key == "gray":
            return A.ToGray(p=1.0)
        elif aug_key == "hflip":
            return A.HorizontalFlip(p=1.0)
        elif aug_key == "vflip":
            return A.VerticalFlip(p=1.0)
        elif aug_key == "rotate":
            if is_preview:
                return A.SafeRotate(limit=(v_max, v_max), p=1.0, border_mode=cv2.BORDER_CONSTANT)
            return A.SafeRotate(limit=v_max, p=1.0, border_mode=cv2.BORDER_CONSTANT)
        elif aug_key == "shear":
            if is_preview:
                return A.Affine(shear=(v_max, v_max), p=1.0, border_mode=cv2.BORDER_CONSTANT)
            return A.Affine(shear=(-v_max, v_max), p=1.0, border_mode=cv2.BORDER_CONSTANT)
        elif aug_key == "zoom":
            if is_preview:
                return A.Affine(scale=(1.0 + v_max, 1.0 + v_max), p=1.0, border_mode=cv2.BORDER_CONSTANT)
            return A.Affine(scale=(1.0, 1.0 + v_max), p=1.0, border_mode=cv2.BORDER_CONSTANT)
        return None

    def get_active_augmentations(self):
        colors = []
        distortions = []
        for ctrl in self.augs:
            if ctrl.cb.isChecked():
                if ctrl.aug_type == "color":
                    colors.append(ctrl)
                else:
                    distortions.append(ctrl)
        return colors, distortions

    def create_pipeline(self, color_ctrl, dist_ctrl, is_preview=False):
        transforms = []
        if color_ctrl:
            t = self.get_albumentation_transform(color_ctrl.key, color_ctrl.get_value(), is_preview)
            if t: transforms.append(t)
        if dist_ctrl:
            t = self.get_albumentation_transform(dist_ctrl.key, dist_ctrl.get_value(), is_preview)
            if t: transforms.append(t)
            
        if not transforms:
            return None
            
        return A.Compose(
            transforms, 
            keypoint_params=A.KeypointParams(format='xy', remove_invisible=False)
        )

    def update_preview(self):
        if self.original_img_data is None:
            return
            
        img, polygons, classes = self.original_img_data
        
        colors, distortions = self.get_active_augmentations()
        c_ctrl = random.choice(colors) if colors else None
        d_ctrl = random.choice(distortions) if distortions else None
        
        pipeline = self.create_pipeline(c_ctrl, d_ctrl, is_preview=True)
        if pipeline:
            try:
                img_h, img_w = img.shape[:2]
                keypoints = []
                poly_indices = []
                for poly, is_bbox in polygons:
                    start_idx = len(keypoints)
                    for px, py in poly:
                        keypoints.append((px * img_w, py * img_h))
                    poly_indices.append((start_idx, len(keypoints), is_bbox))
                    
                augmented = pipeline(image=img, keypoints=keypoints)
                aug_img = augmented['image']
                aug_keypoints = augmented['keypoints']
                
                aug_h, aug_w = aug_img.shape[:2]
                aug_polygons = []
                for start_idx, end_idx, is_bbox in poly_indices:
                    poly_pts = aug_keypoints[start_idx:end_idx]
                    norm_poly = []
                    for px, py in poly_pts:
                        nx = max(0.0, min(1.0, px / aug_w))
                        ny = max(0.0, min(1.0, py / aug_h))
                        norm_poly.append((nx, ny))
                    aug_polygons.append((norm_poly, is_bbox))
                self.display_image(aug_img, aug_polygons, classes, self.lbl_aug_img)
            except Exception as e:
                print("Augmentation error:", e)
                self.lbl_aug_img.setText("Error applying augmentation")
        else:
            self.display_image(img, polygons, classes, self.lbl_aug_img)
            
    def display_image(self, img, polygons, classes, label_widget):
        res = img.copy()
        h, w = res.shape[:2]
        for (poly, is_bbox), c in zip(polygons, classes):
            if not poly: continue
            pts = np.array([[(int(px * w), int(py * h)) for px, py in poly]], np.int32)
            cv2.polylines(res, [pts], isClosed=True, color=(0, 255, 0), thickness=5)
            
            x1 = int(pts[0][0][0])
            y1 = int(pts[0][0][1])
            cv2.putText(res, str(c), (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(res, str(c), (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            
        h, w, ch = res.shape
        bytes_per_line = ch * w
        qimg = QImage(res.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        
        w_l = max(1, label_widget.width())
        h_l = max(1, label_widget.height())
        label_widget.setPixmap(pixmap.scaled(w_l, h_l, Qt.AspectRatioMode.KeepAspectRatio))

    def save_config(self):
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Config", "", "JSON Files (*.json)")
        if file_path:
            conf = {"factor": self.spin_factor.value(), "augs": {}}
            for ctrl in self.augs:
                conf["augs"][ctrl.key] = ctrl.get_config()
            with open(file_path, 'w') as f:
                json.dump(conf, f, indent=4)
            QMessageBox.information(self, "Success", "Configuration saved!")

    def load_config(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Load Config", "", "JSON Files (*.json)")
        if file_path:
            with open(file_path, 'r') as f:
                conf = json.load(f)
            self.spin_factor.setValue(conf.get("factor", 1))
            augs_conf = conf.get("augs", {})
            for ctrl in self.augs:
                if ctrl.key in augs_conf:
                    ctrl.set_config(augs_conf[ctrl.key])
            self.update_preview()
            
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.original_img_data:
            self.display_image(self.original_img_data[0], self.original_img_data[1], self.original_img_data[2], self.lbl_orig_img)
            self.update_preview()

    def generate_dataset(self):
        if not self.input_dir or not self.output_dir:
            QMessageBox.warning(self, "Error", "Please select input and output directories.")
            return
            
        if self.input_dir == self.output_dir:
            QMessageBox.warning(self, "Error", "Output directory must be different from input directory to avoid polluting the original dataset.")
            return

        colors, distortions = self.get_active_augmentations()
        if not colors and not distortions:
            QMessageBox.warning(self, "Error", "Please enable at least one augmentation.")
            return
            
        factor = self.spin_factor.value()
        
        combos = []
        if colors and distortions:
            for c in colors:
                for d in distortions:
                    combos.append((c, d))
        elif colors:
            for c in colors:
                combos.append((c, None))
        elif distortions:
            for d in distortions:
                combos.append((None, d))
                
        if factor > len(combos):
            QMessageBox.warning(self, "Warning", f"Factor ({factor}) is larger than possible unique combinations ({len(combos)}). Limiting factor to {len(combos)}.")
            factor = len(combos)

        try:
            if os.path.exists(self.output_dir):
                reply = QMessageBox.question(self, "Output Directory Exists", "Output directory already exists. New files will be merged and may overwrite existing ones. Continue?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                if reply == QMessageBox.StandardButton.No:
                    return
            else:
                os.makedirs(self.output_dir)
                
            self.btn_generate.setEnabled(False)
            self.lbl_aug_img.setText("Copying dataset...")
            QApplication.processEvents()
            
            shutil.copytree(self.input_dir, self.output_dir, dirs_exist_ok=True)
            
            train_img_dir = os.path.join(self.output_dir, "train", "images")
            train_lbl_dir = os.path.join(self.output_dir, "train", "labels")
            
            if not os.path.exists(train_img_dir):
                QMessageBox.warning(self, "Error", "Could not find train/images in the output dataset.")
                self.btn_generate.setEnabled(True)
                return
                
            orig_images = [f for f in os.listdir(train_img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            orig_images = [f for f in orig_images if "_aug_" not in f]
            
            total = len(orig_images)
            
            progress = QProgressDialog("Generating Augmentations...", "Cancel", 0, total, self)
            progress.setWindowTitle("Please wait")
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setMinimumDuration(0)
            
            for i, img_name in enumerate(orig_images):
                if progress.wasCanceled():
                    break
                progress.setValue(i)
                progress.setLabelText(f"Generating Augmentations: {i}/{total} images processed")
                QApplication.processEvents()
                
                img_path = os.path.join(train_img_dir, img_name)
                base_name = os.path.splitext(img_name)[0]
                ext = os.path.splitext(img_name)[1]
                lbl_path = os.path.join(train_lbl_dir, base_name + ".txt")
                
                img = cv2.imread(img_path, cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
                if img is None: continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                polygons = []
                classes = []
                if os.path.exists(lbl_path):
                    with open(lbl_path, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                c = int(parts[0])
                                pts = [float(v) for v in parts[1:]]
                                is_bbox = False
                                if len(pts) == 4:
                                    xc, yc, bw, bh = pts
                                    poly = [
                                        (xc - bw/2, yc - bh/2), (xc + bw/2, yc - bh/2),
                                        (xc + bw/2, yc + bh/2), (xc - bw/2, yc + bh/2)
                                    ]
                                    is_bbox = True
                                else:
                                    poly = [(pts[j], pts[j+1]) for j in range(0, len(pts)-1, 2)]
                                polygons.append((poly, is_bbox))
                                classes.append(c)
                                
                random.shuffle(combos)
                selected_combos = combos[:factor]
                
                for aug_idx, (c_ctrl, d_ctrl) in enumerate(selected_combos):
                    pipeline = self.create_pipeline(c_ctrl, d_ctrl)
                    if not pipeline: continue
                    
                    try:
                        img_h, img_w = img.shape[:2]
                        keypoints = []
                        poly_indices = []
                        for poly, is_bbox in polygons:
                            start_idx = len(keypoints)
                            for px, py in poly:
                                keypoints.append((px * img_w, py * img_h))
                            poly_indices.append((start_idx, len(keypoints), is_bbox))
                            
                        augmented = pipeline(image=img, keypoints=keypoints)
                        aug_img = augmented['image']
                        aug_keypoints = augmented['keypoints']
                        
                        aug_h, aug_w = aug_img.shape[:2]
                        aug_polygons = []
                        for start_idx, end_idx, is_bbox in poly_indices:
                            poly_pts = aug_keypoints[start_idx:end_idx]
                            norm_poly = []
                            for px, py in poly_pts:
                                nx = max(0.0, min(1.0, px / aug_w))
                                ny = max(0.0, min(1.0, py / aug_h))
                                norm_poly.append((nx, ny))
                            aug_polygons.append((norm_poly, is_bbox))
                        
                        new_img_name = f"{base_name}_aug_{aug_idx}{ext}"
                        new_lbl_name = f"{base_name}_aug_{aug_idx}.txt"
                        
                        cv2.imwrite(os.path.join(train_img_dir, new_img_name), cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
                        
                        with open(os.path.join(train_lbl_dir, new_lbl_name), 'w') as f:
                            for (poly, is_bbox), cls in zip(aug_polygons, classes):
                                if not poly: continue
                                if is_bbox:
                                    xs = [p[0] for p in poly]
                                    ys = [p[1] for p in poly]
                                    xmin, xmax = min(xs), max(xs)
                                    ymin, ymax = min(ys), max(ys)
                                    xc = (xmin + xmax) / 2
                                    yc = (ymin + ymax) / 2
                                    w = xmax - xmin
                                    h = ymax - ymin
                                    f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                                else:
                                    poly_str = " ".join([f"{px:.6f} {py:.6f}" for px, py in poly])
                                    f.write(f"{cls} {poly_str}\n")
                                
                    except Exception as e:
                        print(f"Failed to augment {img_name} with combo idx {aug_idx}: {e}")
            
            progress.setValue(total)
            if not progress.wasCanceled():
                self.lbl_aug_img.setText("Generation Complete!")
                QMessageBox.information(self, "Success", "Augmentation generation complete!")
            else:
                self.lbl_aug_img.setText("Generation Canceled.")
                
        except Exception as e:
            QMessageBox.critical(self, "Error", f"An error occurred: {str(e)}")
        finally:
            self.btn_generate.setEnabled(True)
            self.update_preview()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
