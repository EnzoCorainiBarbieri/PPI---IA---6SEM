from flask import Flask, render_template, Response
import cv2
import threading
import time
import sys
import os
from pathlib import Path

app = Flask(__name__)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class RealtimeProcessor:
    def __init__(self):
        self.cap = None
        self.frame = None
        self.processed_frame = None
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        
        self.id_model = None
        self.id_names = {}
        self._load_id_model()
        
        self._import_realtime_functions()
        
    def _load_id_model(self):
        """Carrega apenas o modelo de ID atualizado"""
        try:
            id_model_path = Path("models/id_lbph.xml")
            if id_model_path.exists():
                print("Carregando modelo de ID atualizado...")
                recognizer = cv2.face.LBPHFaceRecognizer_create()
                recognizer.read(str(id_model_path))
                self.id_model = recognizer
                
                names_path = Path("models/id_lbph.names.txt")
                if names_path.exists():
                    with open(names_path, 'r', encoding='utf-8') as f:
                        for line in f:
                            if line.strip():
                                parts = line.split("\t", 1)
                                if len(parts) == 2:
                                    self.id_names[int(parts[0])] = parts[1].strip()
                    print(f"Nomes carregados: {list(self.id_names.values())}")
                    
        except Exception as e:
            print(f"Erro ao carregar modelo ID: {e}")

    def _import_realtime_functions(self):
        """Importa todas as funções do seu código realtime_all_in_one.py"""
        try:
            import realtime_all_in_one as rt
            
            self.rt_module = rt
            
            self.detect_face = rt.detect_face
            self.facemark_lbf = rt.facemark_lbf
            self.landmarks_68 = rt.landmarks_68
            self.ear_from_landmarks = rt.ear_from_landmarks
            self.top_emotion = rt.top_emotion
            self.put_txt = rt.put_txt
            self.bar = rt.bar
            
            try:
                self.BlinkFSM = rt.BlinkFSM
                self.compute_frame_measures = rt.compute_frame_measures
            except:
                print("Algumas funções não disponíveis")
            
            print("Todas as funções do realtime_all_in_one importadas!")
            
        except Exception as e:
            print(f"Erro ao importar funções: {e}")
            self._setup_fallback_functions()

    def _setup_fallback_functions(self):
        """Setup de funções fallback se a importação falhar"""
        def fallback_detect_face(gray):
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            return faces[0] if len(faces) > 0 else None
        
        def fallback_put_txt(img, s, org, col=(255,255,255), scale=0.7, th=2):
            x, y = org
            cv2.putText(img, s, (x+1, y+1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), th+2, cv2.LINE_AA)
            cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)
        
        def fallback_bar(img, val, org=(12,88), w=240, h=12):
            x, y = org
            v = max(0.0, min(1.0, val))
            cv2.rectangle(img, (x, y), (x+w, y+h), (60,60,60), 1, cv2.LINE_AA)
            cv2.rectangle(img, (x, y), (x+int(w*v), y+h), (80,200,80), -1, cv2.LINE_AA)
        
        self.detect_face = fallback_detect_face
        self.put_txt = fallback_put_txt
        self.bar = fallback_bar
        self.top_emotion = lambda x, backend="fer": ("neutro", 0.5, "none")

    def start(self):
        """Inicia a câmera e o processamento"""
        if self.running:
            return True
            
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                print("Erro: Não foi possível abrir a câmera")
                return False
                
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            self.fm = self.facemark_lbf() if hasattr(self, 'facemark_lbf') else None
            self.fsm = self.BlinkFSM(fps=30) if hasattr(self, 'BlinkFSM') else None
            
            self.running = True
            self.thread = threading.Thread(target=self._process_frames)
            self.thread.daemon = True
            self.thread.start()
            
            return True
            
        except Exception as e:
            print(f"Erro ao iniciar: {e}")
            return False

    def _process_frames(self):
        """Processa os frames usando a MESMA lógica do seu código"""
        frame_count = 0
        
        self.prev_lm = None
        self.micro_idx = 0.0
        self.blink_count = 0
        self.ear_ema = None
        
        while self.running:
            try:
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    processed = self._process_frame_like_realtime(frame, frame_count)
                    frame_count += 1
                    
                    with self.lock:
                        self.processed_frame = processed
                else:
                    time.sleep(0.033)
                    
            except Exception as e:
                time.sleep(0.1)

    def _process_frame_like_realtime(self, frame, frame_count):
        """Processa o frame EXATAMENTE como no realtime_all_in_one.py"""
        try:
            disp = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            face = self.detect_face(gray)
            
            emo_lbl, emo_p, emo_back = "...", 0.0, "none"
            name_txt = "desconhecido"
            ear = le = re = None
            thr_c = thr_o = None
            
            if face is not None:
                x, y, w, h = face
                cv2.rectangle(disp, (x, y), (x+w, y+h), (0, 255, 255), 2, cv2.LINE_AA)
                
                if self.id_model is not None:
                    try:
                        face_roi = gray[y:y+h, x:x+w]
                        face_resized = cv2.resize(face_roi, (160, 160), interpolation=cv2.INTER_AREA)
                        
                        pid, conf = self.id_model.predict(face_resized)
                        
                        if conf < 80 and pid in self.id_names:  
                            name_txt = f"{self.id_names[pid]} (conf={conf:.1f})"
                        else:
                            name_txt = f"desconhecido (conf={conf:.1f})"
                            
                    except Exception as e:
                        name_txt = "erro_id"
                        print(f"Erro no ID: {e}")
                else:
                    name_txt = "sem_modelo_id"
                
                if self.fm is not None:
                    lm = self.landmarks_68(gray, face, self.fm)
                    
                    if lm is not None:
                        for p in lm.astype(int):
                            cv2.circle(disp, (p[0], p[1]), 1, (0, 0, 255), -1, cv2.LINE_AA)
                        
                        try:
                            roi_emo = frame[y:y+h, x:x+w]
                            emo_lbl, emo_p, emo_back = self.top_emotion(roi_emo, backend="fer")
                            self.put_txt(disp, f"{emo_lbl} {emo_p:.2f}", (x+4, max(18, y-6)), (0, 255, 180))
                        except:
                            emo_lbl, emo_p, emo_back = "erro", 0.0, "none"
                        
                        try:
                            ear, le, re = self.ear_from_landmarks(lm)
                            
                            if ear is not None:
                                self.ear_ema = ear if self.ear_ema is None else (0.7 * self.ear_ema + 0.3 * ear)
                            
                            if self.fsm is not None and ear is not None:
                                thr_c, thr_o, added = self.fsm.update(ear, le, re, w)
                                if added:
                                    self.blink_count += 1
                            
                            if le is not None and re is not None:
                                eye_closed = (thr_c is not None and le < thr_c and re < thr_c)
                                eye_color = (0, 0, 255) if eye_closed else (0, 200, 0)
                                
                                eye_points_l = lm[36:42].astype(int)
                                eye_points_r = lm[42:48].astype(int)
                                cv2.polylines(disp, [eye_points_l], True, eye_color, 2, cv2.LINE_AA)
                                cv2.polylines(disp, [eye_points_r], True, eye_color, 2, cv2.LINE_AA)
                                
                        except Exception as e:
                            print(f"⚠️ Erro no EAR: {e}")
                        
                        if self.prev_lm is not None and self.prev_lm.shape == lm.shape:
                            import numpy as np
                            diff = lm - self.prev_lm
                            mag = np.linalg.norm(diff, axis=1)
                            mi = float(np.median(mag)) if mag.size else 0.0
                            self.micro_idx = 0.9 * self.micro_idx + 0.1 * min(mi/3.0, 1.0)
                        
                        self.prev_lm = lm.copy()
                
                else:
                    self.prev_lm = None
            
            else:
                self.prev_lm = None
                self.micro_idx = 0.95 * self.micro_idx
            
            self.put_txt(disp, f"ID: {name_txt}", (12, 28), (0, 255, 255))
            self.put_txt(disp, f"Emocao: {emo_lbl} ({emo_p:.2f}) [{emo_back}]", (12, 48), (0, 200, 255))
            
            if ear is not None:
                ear_display = self.ear_ema if self.ear_ema is not None else ear
                self.put_txt(disp, f"EAR: {ear_display:.3f}  Blinks: {self.blink_count}", (12, 68))
            
            self.put_txt(disp, "Micro-indice (0-1)", (12, 88))
            self.bar(disp, self.micro_idx, (12, 106), 260, 10)
            
            model_status = "ID ATUALIZADO" if self.id_model is not None else "⚠️ SEM MODELO ID"
            self.put_txt(disp, model_status, (12, 132), (0, 255, 0) if self.id_model else (0, 0, 255), 0.6, 1)
            
            if ear is not None and thr_c is not None and le is not None and re is not None:
                if le < thr_c and re < thr_c:
                    cv2.rectangle(disp, (6, 6), (disp.shape[1]-6, disp.shape[0]-6), (0, 0, 255), 2, cv2.LINE_AA)
            
            # REMOVIDO: "TRANSMISSÃO AO VIVO" foi removido aqui
            return disp
            
        except Exception as e:
            return frame

    def get_frame(self):
        """Retorna o frame processado como JPEG"""
        with self.lock:
            if self.processed_frame is not None:
                try:
                    _, jpeg = cv2.imencode('.jpg', self.processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    return jpeg.tobytes()
                except Exception as e:
                    print(f"Erro ao codificar frame: {e}")
            
            return self._get_fallback_frame()

    def _get_fallback_frame(self):
        """Frame de fallback"""
        try:
            import numpy as np
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            
            self.put_txt(frame, "SISTEMA INICIANDO...", 
                       (50, 150), (0, 255, 255), 0.8, 2)
            
            if self.id_model is not None:
                self.put_txt(frame, "Modelo de ID carregado", 
                           (50, 200), (0, 255, 0), 0.6, 1)
            
            _, jpeg = cv2.imencode('.jpg', frame)
            return jpeg.tobytes()
        except:
            return None

    def stop(self):
        """Para o processamento"""
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()

processor = RealtimeProcessor()

@app.route('/')
def index():
    if not processor.running:
        processor.start()
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            frame = processor.get_frame()
            if frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n'
                       b'\r\n' + frame + b'\r\n')
            time.sleep(0.033)
    
    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

import atexit
@atexit.register
def cleanup():
    processor.stop()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)