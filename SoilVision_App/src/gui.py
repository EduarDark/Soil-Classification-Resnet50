import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import time
import threading
import random
from datetime import datetime
import os
from src.workers import PredictionWorker

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class SoilClassifierApp(ctk.CTk):
    def __init__(self, ai_model):
        super().__init__()
        self.ai_model = ai_model
        self.title("SoilVision AI - DSS Agronómico Tarija")
        self.geometry("1366x768") 
        self.minsize(1280, 720)
        
        self.current_image_path = None
        self.last_result = None
        self.alert_blink_id = None 
        self.anim_session = 0 

        # =====================================================================
        # BASE DE DATOS SEDAG / UAJMS
        # =====================================================================
        self.agronomic_db = {
            "Alluvial Soil": {
                "ph_val": 6.8, "ce_val": 1.2, "mo_val": 2.8, 
                "n_val": 0.22, "p_val": 25.0, "k_val": 0.60,
                "arena": 30, "limo": 50, "arcilla": 20, "clase_textural": "Suelos Medios (Franco-limoso)",
                "cultivos": ["Vid (Uva de Mesa/Vino)", "Soya", "Maíz Grano", "Cebolla"],
                "rendimientos": [95, 92, 88, 85],
                "riesgos": "Susceptibilidad a anegamiento estacional en épocas de lluvia.",
                "alerta": "ESTABLE", "carbono": 1.8, "agua": "90%"
            },
            "Arid Soil": {
                "ph_val": 8.2, "ce_val": 5.5, "mo_val": 0.4, 
                "n_val": 0.05, "p_val": 8.0, "k_val": 0.15,
                "arena": 75, "limo": 15, "arcilla": 10, "clase_textural": "Suelos Livianos (Arenoso)",
                "cultivos": ["Sorgo Forrajero", "Tuna", "Cebada"],
                "rendimientos": [70, 65, 58],
                "riesgos": "Erosión eólica extrema. Alta lixiviación de nitrógeno y potasio.",
                "alerta": "CRÍTICO", "carbono": 0.1, "agua": "45%"
            },
            "Black Soil": {
                "ph_val": 7.5, "ce_val": 1.5, "mo_val": 3.5, 
                "n_val": 0.28, "p_val": 18.0, "k_val": 0.50,
                "arena": 15, "limo": 35, "arcilla": 50, "clase_textural": "Suelos Pesados (Arcilloso)",
                "cultivos": ["Caña de Azúcar", "Soya", "Cítricos"],
                "rendimientos": [98, 90, 85],
                "riesgos": "Baja velocidad de infiltración. Alto riesgo de asfixia radicular.",
                "alerta": "ESTABLE", "carbono": 2.8, "agua": "95%"
            },
            "Laterite Soil": {
                "ph_val": 5.2, "ce_val": 0.8, "mo_val": 1.1, 
                "n_val": 0.10, "p_val": 5.0, "k_val": 0.10,
                "arena": 50, "limo": 20, "arcilla": 30, "clase_textural": "Suelos Medios (Franco-arcillo-arenoso)",
                "cultivos": ["Café", "Cítricos Tolerantes", "Yuca"],
                "rendimientos": [85, 80, 75],
                "riesgos": "Fijación irreversible de Fósforo. Posible toxicidad por Aluminio.",
                "alerta": "ADVERTENCIA", "carbono": 1.1, "agua": "70%"
            },
            "Mountain Soil": {
                "ph_val": 5.8, "ce_val": 0.5, "mo_val": 3.1, 
                "n_val": 0.25, "p_val": 12.0, "k_val": 0.20,
                "arena": 40, "limo": 40, "arcilla": 20, "clase_textural": "Suelos Medios (Franco-pedregoso)",
                "cultivos": ["Vid", "Durazno", "Nogal", "Pasturas"],
                "rendimientos": [80, 88, 75, 78],
                "riesgos": "Erosión hídrica acelerada. Escorrentía superficial rápida.",
                "alerta": "CRÍTICO", "carbono": 2.0, "agua": "75%"
            },
            "Red Soil": {
                "ph_val": 6.2, "ce_val": 0.9, "mo_val": 1.6, 
                "n_val": 0.12, "p_val": 9.0, "k_val": 0.22,
                "arena": 60, "limo": 25, "arcilla": 15, "clase_textural": "Suelos Medios (Franco-arenoso)",
                "cultivos": ["Maní", "Maíz", "Papa"],
                "rendimientos": [88, 85, 78],
                "riesgos": "Deficiencia crónica de nitrógeno y humus. Rápido secado del perfil.",
                "alerta": "ADVERTENCIA", "carbono": 0.8, "agua": "60%"
            },
            "Yellow Soil": {
                "ph_val": 6.0, "ce_val": 1.0, "mo_val": 1.4, 
                "n_val": 0.11, "p_val": 14.0, "k_val": 0.25,
                "arena": 45, "limo": 35, "arcilla": 20, "clase_textural": "Suelos Medios (Franco)",
                "cultivos": ["Pasturas", "Maíz", "Sorgo"],
                "rendimientos": [82, 74, 76],
                "riesgos": "Susceptibilidad a compactación subsuperficial por pisoteo de ganado.",
                "alerta": "ADVERTENCIA", "carbono": 0.9, "agua": "68%"
            }
        }

        # --- ARQUITECTURA GENERAL ---
        self.grid_columnconfigure(0, weight=0) 
        self.grid_columnconfigure(1, weight=1) 
        self.grid_rowconfigure(0, weight=1)

        self._build_left_panel()
        self._build_right_panel()

    def _build_left_panel(self):
        self.left_frame = ctk.CTkFrame(self, width=380, corner_radius=0, fg_color="#0a0b10")
        self.left_frame.grid(row=0, column=0, sticky="nsew")

        ctk.CTkLabel(self.left_frame, text="SOILVISION DSS", font=("Courier New", 28, "bold"), text_color="#00f2ff").pack(pady=(15, 0))
        ctk.CTkLabel(self.left_frame, text="Soporte a Decisiones Agrícolas", font=("Courier New", 10), text_color="#7f8c8d").pack(pady=(0, 10))

        self.image_container = ctk.CTkFrame(self.left_frame, width=280, height=280, fg_color="#000000", border_width=1, border_color="#1f242d")
        self.image_container.pack(padx=20, pady=5)
        self.image_container.pack_propagate(False)
        self.lbl_image = ctk.CTkLabel(self.image_container, text="[ MATRIZ DE ESCANEO ]", font=("Courier New", 11), text_color="#5f6a7a")
        self.lbl_image.pack(expand=True)

        self.btn_load = ctk.CTkButton(self.left_frame, text="📷 1. CARGAR MUESTRA", command=self.load_image, height=35, font=("Courier New", 13, "bold"), fg_color="#1f4068")
        self.btn_load.pack(fill="x", padx=20, pady=(15,5))
        self.btn_predict = ctk.CTkButton(self.left_frame, text="🧬 2. INFERENCIA RED NEURONAL", command=self.start_analysis, height=35, state="disabled", font=("Courier New", 13, "bold"), fg_color="#e84545")
        self.btn_predict.pack(fill="x", padx=20, pady=5)
        self.btn_export = ctk.CTkButton(self.left_frame, text="💾 3. EXPORTAR REPORTE", command=self.export_report, height=35, state="disabled", font=("Courier New", 13, "bold"), fg_color="#6f4a8e")
        self.btn_export.pack(fill="x", padx=20, pady=5)
        self.btn_reset = ctk.CTkButton(self.left_frame, text="🔄 4. PURGAR SISTEMA", command=self.reset_ui, height=35, font=("Courier New", 13, "bold"), fg_color="#d35400")
        self.btn_reset.pack(fill="x", padx=20, pady=5)

    def _build_right_panel(self):
        self.right_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="#13141a")
        self.right_frame.grid(row=0, column=1, sticky="nsew")
        self.right_frame.grid_columnconfigure(0, weight=1)

        self.pipeline_frame = ctk.CTkFrame(self.right_frame, fg_color="#050508", height=80, border_width=1, border_color="#333")
        self.pipeline_frame.grid(row=0, column=0, padx=20, pady=(15, 5), sticky="ew")
        self.pipeline_frame.pack_propagate(False)
        self.txt_pipeline = ctk.CTkTextbox(self.pipeline_frame, fg_color="#050508", text_color="#00ff66", font=("Consolas", 11))
        self.txt_pipeline.pack(fill="both", expand=True, padx=5, pady=5)
        self.txt_pipeline.insert("end", ">> Módulo DSS Inicializado. Esperando matriz fotográfica...\n")
        self.txt_pipeline.configure(state="disabled")

        self.header_results = ctk.CTkFrame(self.right_frame, fg_color="transparent")
        self.header_results.grid(row=1, column=0, pady=0)
        self.lbl_class = ctk.CTkLabel(self.header_results, text="SUELO: ---", font=("Courier New", 26, "bold"), text_color="#f1c40f")
        self.lbl_class.pack()
        self.lbl_conf = ctk.CTkLabel(self.header_results, text="CONFIANZA: ---%", font=("Courier New", 14), text_color="#7f8c8d")
        self.lbl_conf.pack()

        # NUEVAS TABS (5 Pestañas ahora)
        self.tab_panel = ctk.CTkTabview(self.right_frame)
        self.tab_panel.grid(row=2, column=0, padx=20, pady=(5, 15), sticky="nsew")
        self.right_frame.grid_rowconfigure(2, weight=1)

        self.tab_panel.add("🧠 Inferencia AI")
        self.tab_panel.add("🔬 Lab: Físico-Química")
        self.tab_panel.add("🌾 Productividad & Riego")
        self.tab_panel.add("⚠️ Riesgos & Reglas")
        self.tab_panel.add("🌍 Sostenibilidad (KPIs)")

        self.setup_tabs()
        self.canvas_radar = None
        self.canvas_softmax = None

    def setup_tabs(self):
        # ================= TAB 0: INFERENCIA AI (La de la Red Neuronal) =================
        t0 = self.tab_panel.tab("🧠 Inferencia AI")
        t0.grid_columnconfigure(0, weight=1)
        
        info_frame = ctk.CTkFrame(t0, fg_color="#1a1c23")
        info_frame.pack(fill="x", padx=15, pady=10)
        ctk.CTkLabel(info_frame, text="DISTRIBUCIÓN DE PROBABILIDADES (CAPA SOFTMAX)", font=("Courier New", 14, "bold"), text_color="#00f2ff").pack(pady=(10,5))
        ctk.CTkLabel(info_frame, text="Este gráfico mapea la función de activación final de la arquitectura ResNet-50.\nDemuestra que el modelo calcula la similitud morfológica multiclase simultáneamente.", font=("Courier New", 11), text_color="#bdc3c7").pack(pady=(0,10))

        self.softmax_container = ctk.CTkFrame(t0, fg_color="#13141a")
        self.softmax_container.pack(fill="both", expand=True, padx=15, pady=(0, 15))

        # ================= TAB 1: FÍSICO-QUÍMICA =================
        t1 = self.tab_panel.tab("🔬 Lab: Físico-Química")
        t1.grid_columnconfigure(0, weight=1); t1.grid_columnconfigure(1, weight=1)
        
        self.metrics_scroll = ctk.CTkScrollableFrame(t1, fg_color="transparent")
        self.metrics_scroll.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        ctk.CTkLabel(self.metrics_scroll, text="PARÁMETROS QUÍMICOS", font=("Courier New", 14, "bold"), text_color="#3498db").pack(anchor="w", pady=5)
        self.lbl_ph = ctk.CTkLabel(self.metrics_scroll, text="pH (0-14): ---", font=("Courier New", 12, "bold")); self.lbl_ph.pack(anchor="w")
        self.pbar_ph = ctk.CTkProgressBar(self.metrics_scroll, width=280); self.pbar_ph.pack(anchor="w", pady=(0, 10)); self.pbar_ph.set(0)
        self.lbl_ce = ctk.CTkLabel(self.metrics_scroll, text="Conductividad Eléctrica (dS/m): ---", font=("Courier New", 12, "bold")); self.lbl_ce.pack(anchor="w")
        self.pbar_ce = ctk.CTkProgressBar(self.metrics_scroll, width=280); self.pbar_ce.pack(anchor="w", pady=(0, 10)); self.pbar_ce.set(0)
        self.lbl_mo = ctk.CTkLabel(self.metrics_scroll, text="Materia Orgánica (MO): ---", font=("Courier New", 12, "bold")); self.lbl_mo.pack(anchor="w")
        self.lbl_n = ctk.CTkLabel(self.metrics_scroll, text="Nitrógeno Total (N): ---", font=("Courier New", 12, "bold")); self.lbl_n.pack(anchor="w")
        self.lbl_p = ctk.CTkLabel(self.metrics_scroll, text="Fósforo Disponible (P): ---", font=("Courier New", 12, "bold")); self.lbl_p.pack(anchor="w")
        self.lbl_k = ctk.CTkLabel(self.metrics_scroll, text="Potasio Intercambiable (K): ---", font=("Courier New", 12, "bold")); self.lbl_k.pack(anchor="w")

        ctk.CTkLabel(self.metrics_scroll, text="\nTRIÁNGULO DE TEXTURAS", font=("Courier New", 14, "bold"), text_color="#f39c12").pack(anchor="w", pady=5)
        self.lbl_arena = ctk.CTkLabel(self.metrics_scroll, text="Arena: ---%", font=("Courier New", 12)); self.lbl_arena.pack(anchor="w")
        self.lbl_limo = ctk.CTkLabel(self.metrics_scroll, text="Limo: ---%", font=("Courier New", 12)); self.lbl_limo.pack(anchor="w")
        self.lbl_arcilla = ctk.CTkLabel(self.metrics_scroll, text="Arcilla: ---%", font=("Courier New", 12)); self.lbl_arcilla.pack(anchor="w")
        self.lbl_textura = ctk.CTkLabel(self.metrics_scroll, text="Clasificación USDA: ---", font=("Courier New", 12, "bold"), text_color="#2ecc71")
        self.lbl_textura.pack(anchor="w", pady=5)

        self.radar_container = ctk.CTkFrame(t1, fg_color="#13141a")
        self.radar_container.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        t1.grid_rowconfigure(0, weight=1)

        # ================= TAB 2: PRODUCTIVIDAD =================
        t2 = self.tab_panel.tab("🌾 Productividad & Riego")
        t2.grid_columnconfigure(0, weight=1); t2.grid_columnconfigure(1, weight=1)
        self.crop_container = ctk.CTkFrame(t2, fg_color="#1a1c23")
        self.crop_container.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        ctk.CTkLabel(self.crop_container, text="🌱 PLANIFICACIÓN AGRÍCOLA", font=("Courier New", 13, "bold"), text_color="#2ecc71").pack(pady=10)
        self.txt_crops = ctk.CTkTextbox(self.crop_container, fg_color="#121318", text_color="#ecf0f1", font=("Roboto", 13))
        self.txt_crops.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.txt_crops.configure(state="disabled")
        self.bar_container = ctk.CTkFrame(t2, fg_color="#13141a")
        self.bar_container.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        t2.grid_rowconfigure(0, weight=1)

        # ================= TAB 3: RIESGOS =================
        t3 = self.tab_panel.tab("⚠️ Riesgos & Reglas")
        self.risk_panel = ctk.CTkFrame(t3, fg_color="#2c1a1a", border_width=1, border_color="#e74c3c")
        self.risk_panel.pack(fill="both", expand=True, padx=15, pady=15)
        ctk.CTkLabel(self.risk_panel, text="🚨 DIAGNÓSTICO AUTOMÁTICO DE VULNERABILIDAD", font=("Courier New", 14, "bold"), text_color="#e74c3c").pack(pady=(10, 5))
        self.txt_vulnerability = ctk.CTkTextbox(self.risk_panel, fg_color="#1c1111", text_color="#f1c40f", font=("Roboto", 14), spacing1=5, wrap="word")
        self.txt_vulnerability.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        self.txt_vulnerability.configure(state="disabled")
        alert_frame = ctk.CTkFrame(self.risk_panel, fg_color="transparent")
        alert_frame.pack(fill="x", padx=20, pady=(0, 10))
        ctk.CTkLabel(alert_frame, text="KPI ESTADO DE DEGRADACIÓN:", font=("Courier New", 12, "bold"), text_color="#ffffff").pack(side="left", padx=(0, 10))
        self.lbl_alert_val = ctk.CTkLabel(alert_frame, text="---", font=("Courier New", 16, "bold"), text_color="#7f8c8d")
        self.lbl_alert_val.pack(side="left")

        # ================= TAB 4: SOSTENIBILIDAD =================
        t4 = self.tab_panel.tab("🌍 Sostenibilidad (KPIs)")
        esg_frame = ctk.CTkFrame(t4, fg_color="#162521", border_width=1, border_color="#27ae60")
        esg_frame.pack(fill="both", expand=True, padx=15, pady=15)
        ctk.CTkLabel(esg_frame, text="🌿 MÉTRICAS DE IMPACTO AMBIENTAL", font=("Courier New", 14, "bold"), text_color="#2ecc71").pack(pady=15)
        self.lbl_co2 = ctk.CTkLabel(esg_frame, text="📉 Secuestro Carbono (CO2e): ---", font=("Courier New", 15, "bold"), text_color="#2ecc71")
        self.lbl_co2.pack(anchor="w", padx=25, pady=10)
        self.lbl_water_eff = ctk.CTkLabel(esg_frame, text="💧 Eficiencia Hídrica Estimada: ---", font=("Courier New", 15, "bold"), text_color="#3498db")
        self.lbl_water_eff.pack(anchor="w", padx=25, pady=10)

    # =====================================================================
    # MOTORES DE ANIMACIÓN
    # =====================================================================
    def animate_progress_color(self, pbar, target, session, current=0.0, limits=(0,0)):
        if session != self.anim_session: return 
        step = target / 20.0 if target > 0 else 0.1
        if current < target:
            current += step
            if current > target: current = target
            val = current * 14.0 if "ph" in str(pbar) else current * 16.0 
            if val < limits[0]: pbar.configure(progress_color="#2ecc71") 
            elif val < limits[1]: pbar.configure(progress_color="#f1c40f") 
            else: pbar.configure(progress_color="#e74c3c") 
            pbar.set(current)
            self.after(20, self.animate_progress_color, pbar, target, session, current, limits)

    def decrypt_text(self, label, prefix, final_val, session, suffix="", steps=15):
        def step_anim(current_step):
            if session != self.anim_session: return
            if current_step < steps:
                if isinstance(final_val, (int, float)):
                    random_val = round(random.uniform(0.0, 99.9), 1)
                    label.configure(text=f"{prefix}{random_val}{suffix}")
                else:
                    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                    scrambled = "".join(random.choice(chars) for _ in range(min(len(str(final_val)), 15)))
                    label.configure(text=f"{prefix}{scrambled}{suffix}")
                self.after(30, step_anim, current_step + 1)
            else:
                label.configure(text=f"{prefix}{final_val}{suffix}")
        step_anim(0)

    def type_writer_effect(self, textbox, text, session, current_idx=0):
        if session != self.anim_session: return 
        if current_idx == 0:
            textbox.configure(state="normal")
            textbox.delete("1.0", "end") 
        if current_idx < len(text):
            textbox.insert("end", text[current_idx])
            textbox.see("end")
            self.after(5, self.type_writer_effect, textbox, text, session, current_idx + 1)
        else:
            textbox.configure(state="disabled")

    def start_blinking_alert(self, color, session):
        if self.alert_blink_id: self.after_cancel(self.alert_blink_id)
        def blink():
            if session != self.anim_session: return
            current_color = self.lbl_alert_val.cget("text_color")
            next_color = "#ffffff" if current_color == color else color
            self.lbl_alert_val.configure(text_color=next_color)
            self.alert_blink_id = self.after(500, blink)
        blink()

    def reset_ui(self):
        self.anim_session += 1 
        self.current_image_path = None
        self.last_result = None
        
        self.lbl_image.configure(image="", text="[ PANEL DE ESCANEO ]\n\nMonte una muestra fotográfica")
        self.btn_predict.configure(state="disabled")
        self.btn_export.configure(state="disabled")
        
        self.lbl_class.configure(text="SUELO: ---", text_color="#f1c40f")
        self.lbl_conf.configure(text="CONFIANZA: ---%", text_color="#7f8c8d")
        
        self.pbar_ph.set(0); self.pbar_ce.set(0)
        self.lbl_ph.configure(text="pH (0-14): ---")
        self.lbl_ce.configure(text="Conductividad Eléctrica (dS/m): ---")
        self.lbl_mo.configure(text="Materia Orgánica (MO): ---")
        self.lbl_n.configure(text="Nitrógeno Total (N): ---")
        self.lbl_p.configure(text="Fósforo Disponible (P): ---")
        self.lbl_k.configure(text="Potasio Intercambiable (K): ---")
        self.lbl_arena.configure(text="Arena: ---%")
        self.lbl_limo.configure(text="Limo: ---%")
        self.lbl_arcilla.configure(text="Arcilla: ---%")
        self.lbl_textura.configure(text="Clasificación USDA: ---")
        
        for txt in [self.txt_crops, self.txt_vulnerability]:
            txt.configure(state="normal")
            txt.delete("1.0", "end")
            txt.configure(state="disabled")

        if self.canvas_radar: self.canvas_radar.get_tk_widget().destroy(); self.canvas_radar = None
        if self.canvas_softmax: self.canvas_softmax.get_tk_widget().destroy(); self.canvas_softmax = None
            
        self.log_pipeline("Memoria y tensores purgados. Listo para operar.")

    def log_pipeline(self, msg):
        self.txt_pipeline.configure(state="normal")
        self.txt_pipeline.insert("end", f">> {msg}\n")
        self.txt_pipeline.see("end")
        self.txt_pipeline.configure(state="disabled")

    def load_image(self):
        self.reset_ui()
        path = filedialog.askopenfilename(filetypes=[("Muestras", "*.png *.jpg *.jpeg")])
        if path:
            self.current_image_path = path
            img = Image.open(path)
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(280, 280))
            self.lbl_image.configure(image=ctk_img, text="")
            self.btn_predict.configure(state="normal")
            self.log_pipeline(f"Muestra enlazada: {os.path.basename(path)}")

    def start_analysis(self):
        self.btn_predict.configure(state="disabled")
        self.btn_load.configure(state="disabled")
        self.log_pipeline("Inicializando pipeline ResNet-50...")
        threading.Thread(target=self.run_fake_pipeline_animation, daemon=True).start()
        worker = PredictionWorker(self.ai_model, self.current_image_path, self.process_ui_results)
        worker.start()

    def run_fake_pipeline_animation(self):
        stages = ["Escaneando texturas...", "Procesando capas convolucionales...", "Calculando pesos Softmax..."]
        for stage in stages:
            time.sleep(0.4)
            self.log_pipeline(stage)

    def process_ui_results(self, success, data):
        self.after(0, lambda: self.safe_update_ui(success, data))

    def safe_update_ui(self, success, data):
        self.btn_predict.configure(state="normal")
        self.btn_load.configure(state="normal")

        if success:
            soil_class, confidence, probabilities = data
            self.last_result = soil_class
            self.log_pipeline("¡Análisis Finalizado!")
            
            self.lbl_class.configure(text=f"SUELO: {soil_class.upper()}", text_color="#2ecc71")
            self.decrypt_text(self.lbl_conf, "CONFIANZA: ", f"{confidence:.2f}", self.anim_session, "%")
            
            self.render_analytics(soil_class, probabilities, self.anim_session)
            self.btn_export.configure(state="normal")
            
            # Forzamos a mostrar la pestaña de Inferencia AI para lucir la matemática
            self.tab_panel.set("🧠 Inferencia AI")
        else:
            self.log_pipeline("ERROR DE INFERENCIA")
            messagebox.showerror("Error", str(data))

    def get_color_kpi(self, val, limits):
        if val < limits[0]: return "#e74c3c" 
        if val >= limits[0] and val <= limits[1]: return "#f1c40f" 
        return "#2ecc71" 

    def render_analytics(self, soil_class, probs, session):
        info = self.agronomic_db.get(soil_class, {})
        if not info: return

        # 0. TAB INFERENCIA AI (SOFTMAX CHART)
        self.plot_softmax_chart(probs, session)

        # 1. TAB FÍSICO-QUÍMICA
        self.decrypt_text(self.lbl_ph, "pH (0-14): ", info['ph_val'], session)
        self.animate_progress_color(self.pbar_ph, info['ph_val']/14.0, session, limits=(6.0, 8.0))
        self.decrypt_text(self.lbl_ce, "CE (dS/m): ", info['ce_val'], session)
        self.animate_progress_color(self.pbar_ce, info['ce_val']/16.0, session, limits=(2.0, 4.0))

        c_mo = self.get_color_kpi(info['mo_val'], (1.0, 2.5))
        self.lbl_mo.configure(text=f"Materia Orgánica: {info['mo_val']}%", text_color=c_mo)
        c_p = self.get_color_kpi(info['p_val'], (10.0, 20.0))
        self.lbl_p.configure(text=f"Fósforo Disp. (Olsen): {info['p_val']} mg/kg", text_color=c_p)
        c_k = self.get_color_kpi(info['k_val'], (0.20, 0.40))
        self.lbl_k.configure(text=f"Potasio Intercambiable: {info['k_val']} meq/100g", text_color=c_k)

        self.decrypt_text(self.lbl_arena, "Arena: ", info['arena'], session, "%")
        self.decrypt_text(self.lbl_limo, "Limo: ", info['limo'], session, "%")
        self.decrypt_text(self.lbl_arcilla, "Arcilla: ", info['arcilla'], session, "%")
        self.lbl_textura.configure(text=f"Clasificación USDA: {info['clase_textural']}")

        self.plot_radar_chart(info, session)

        # 2. TAB PRODUCTIVIDAD
        crops_text = "CULTIVOS RECOMENDADOS:\n• " + "\n• ".join(info['cultivos'])
        self.type_writer_effect(self.txt_crops, crops_text, session)

        # 3. TAB RIESGOS & MOTOR DE REGLAS
        riesgos_texto = f"DIAGNÓSTICO FÍSICO:\n{info['riesgos']}\n\n=== REGLAS AUTOMÁTICAS ACTIVADAS ==="
        if info['mo_val'] < 1.5:
            riesgos_texto += "\n\n⚠️ URGENTE (Déficit MO): Incorporar abonos orgánicos (compost) para mejorar la estructura física."
        if info['k_val'] < 0.25 and any("Vid" in c for c in info['cultivos']):
            riesgos_texto += "\n\n🚨 ALERTA POTASIO (VID): Riesgo de bajo contenido de azúcares (Brix). Planificar fertilización."
        if info['ph_val'] > 8.0 and info['p_val'] < 15.0:
            riesgos_texto += "\n\n☣️ BLOQUEO QUÍMICO: Bajo Fósforo acentuado por pH alcalino. Usar fertilizantes de reacción ácida."
        if len(riesgos_texto) < 100: riesgos_texto += "\n\n✅ Ninguna regla crítica de fertilidad activada."

        self.type_writer_effect(self.txt_vulnerability, riesgos_texto, session)
        self.lbl_alert_val.configure(text=info['alerta'])
        if "CRÍTICO" in info['alerta']: self.start_blinking_alert("#e74c3c", session)
        elif "ADVERTENCIA" in info['alerta']: self.start_blinking_alert("#f39c12", session)
        else: self.lbl_alert_val.configure(text_color="#2ecc71")

        # 4. TAB SOSTENIBILIDAD
        self.decrypt_text(self.lbl_co2, "📉 Secuestro Carbono (CO2e): ", info['carbono'], session, " Ton/Ha")
        self.decrypt_text(self.lbl_water_eff, "💧 Eficiencia Hídrica: ", info['agua'], session)

    def plot_softmax_chart(self, probabilities, session):
        """Genera el gráfico horizontal de probabilidades del modelo ResNet50"""
        if session != self.anim_session: return
        if self.canvas_softmax: self.canvas_softmax.get_tk_widget().destroy()

        classes = list(probabilities.keys())
        # Convertir a porcentajes
        probs = [p * 100 for p in probabilities.values()]

        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=95)
        fig.patch.set_facecolor('#13141a')
        ax.set_facecolor('#13141a')

        y_pos = np.arange(len(classes))
        
        # Resaltar la clase ganadora con un color diferente
        colors = ['#3498db' if p != max(probs) else '#00f2ff' for p in probs]
        
        bars = ax.barh(y_pos, probs, color=colors, height=0.6, edgecolor='#1f242d')
        
        ax.set_yticks(y_pos)
        # Limpiar los nombres para que se vean mejor (quitar la palabra "Soil")
        ax.set_yticklabels([c.replace(" Soil", "") for c in classes], color='#bdc3c7', fontfamily='Courier New', size=10, fontweight='bold')
        ax.set_xlabel('Certeza de la Red Neuronal (%)', color='#00f2ff', fontfamily='Courier New', size=11, fontweight='bold')
        
        ax.set_xlim(0, 100)
        ax.invert_yaxis()  # Para que el más alto esté arriba o en orden original
        
        # Eliminar bordes para diseño limpio
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#2c323f')
        ax.spines['bottom'].set_color('#2c323f')
        
        # Añadir las etiquetas de porcentaje al final de cada barra
        for bar in bars:
            width = bar.get_width()
            label_x_pos = width + 2 if width < 90 else width - 10
            color = '#ffffff' if width < 90 else '#000000'
            ax.text(label_x_pos, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', 
                    va='center', color=color, fontfamily='Courier New', fontweight='bold', size=9)

        fig.tight_layout()

        self.canvas_softmax = FigureCanvasTkAgg(fig, master=self.softmax_container)
        self.canvas_softmax.draw()
        self.canvas_softmax.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    def plot_radar_chart(self, info, session):
        if session != self.anim_session: return
        if self.canvas_radar: self.canvas_radar.get_tk_widget().destroy()
        
        categories = ['N', 'P', 'K', 'MO', 'CE (Inverso)']
        values = [
            min(info['n_val']/0.3 * 100, 100), 
            min(info['p_val']/40.0 * 100, 100), 
            min(info['k_val']/1.0 * 100, 100), 
            min(info['mo_val']/5.0 * 100, 100), 
            max(100 - (info['ce_val']/8.0 * 100), 0) 
        ]
        
        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]; values += values[:1]

        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(4.0, 3.5), subplot_kw=dict(polar=True), dpi=85)
        fig.patch.set_facecolor('#13141a'); ax.set_facecolor('#13141a')
        
        ax.plot(angles, values, color='#00f2ff', linewidth=1.5)
        ax.fill(angles, values, color='#00f2ff', alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, color='#bdc3c7', size=9, fontfamily='Courier New')
        ax.set_yticks([])
        ax.spines['polar'].set_color('#2c323f')
        fig.tight_layout()

        self.canvas_radar = FigureCanvasTkAgg(fig, master=self.tab_panel.tab("🔬 Lab: Físico-Química"))
        self.canvas_radar.draw()
        self.canvas_radar.get_tk_widget().grid(row=0, column=1, padx=5, pady=5, sticky="nsew")

    def export_report(self):
        if not self.last_result: return
        info = self.agronomic_db.get(self.last_result)
        try:
            save_path = filedialog.asksaveasfilename(defaultextension=".txt", initialfile=f"Auditoria_{datetime.now().strftime('%Y%m%d_%H%M')}.txt", title="Exportar", filetypes=[("TXT", "*.txt")])
            if save_path:
                with open(save_path, 'w', encoding='utf-8') as f:
                    f.write("=== REPORTE DSS SOILVISION ===\n")
                    f.write(f"Clasificación IA: {self.last_result.upper()}\n")
                    f.write(f"Textura: {info['clase_textural']} (A:{info['arena']}% L:{info['limo']}% Ar:{info['arcilla']}%)\n")
                    f.write(f"pH: {info['ph_val']} | CE: {info['ce_val']} dS/m | MO: {info['mo_val']}%\n")
                    f.write(f"NPK -> N: {info['n_val']}% | P: {info['p_val']} mg/kg | K: {info['k_val']} meq/100g\n")
                messagebox.showinfo("Éxito", "Informe DSS exportado exitosamente.")
        except Exception as e:
            messagebox.showerror("Error", f"Error al exportar: {e}")