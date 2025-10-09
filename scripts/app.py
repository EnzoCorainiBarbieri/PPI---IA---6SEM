from flask import Flask, render_template, Response
import cv2
import threading
import time
import sys
import os
import numpy as np

app = Flask(__name__)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from realtime_all_in_one import (
        detect_face, facemark_lbf, landmarks_68, 
        ear_from_landmarks, compute_frame_measures,
        top_emotion, put_txt, bar
    )
    
    
    try:
        from realtime_all_in_one import BlinkFSM
        blink_available = True
    except:
        blink_available = False
        print("⚠️ BlinkFSM não disponível")
        
except ImportError as e:
    def detect_face(gray):
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        return faces[0] if len(faces) > 0 else None
    
    def put_txt(img, s, org, col=(255,255,255), scale=0.7, th=2):
        x, y = org
        cv2.putText(img, s, (x+1, y+1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), th+2, cv2.LINE_AA)
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)

class RealtimeProcessor:
    def __init__(self):
        self.cap = None
        self.frame = None
        self.processed_frame = None
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        
        self.fm = None
        self.fsm = None
        self._init_components()
        
    def _init_components(self):
        """Inicializa os componentes do seu código"""
        try:
            self.fm = facemark_lbf()
            print("✅ Facemark LBF inicializado")
        except:
            print("⚠️ Facemark LBF não disponível")
            self.fm = None
            
        try:
            if blink_available:
                self.fsm = BlinkFSM(fps=30)
            else:
                self.fsm = None
        except:
            self.fsm = None
            
        self.prev_lm = None
        self.micro_idx = 0.0
        self.blink_count = 0
        self.ear_history = []
        
    def start(self):
        """Inicia a câmera e o processamento"""
        if self.running:
            return True
            
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                return False
                
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            self.running = True
            self.thread = threading.Thread(target=self._process_frames)
            self.thread.daemon = True
            self.thread.start()
            
            return True
            
        except Exception as e:
            return False
    
    def _process_frames(self):
        """Processa os frames usando a mesma lógica do seu código"""
        frame_count = 0
        
        while self.running:
            try:
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    processed = self._process_like_realtime(frame, frame_count)
                    frame_count += 1
                    
                    with self.lock:
                        self.processed_frame = processed
                else:
                    time.sleep(0.033)
                    
            except Exception as e:
                time.sleep(0.1)
    
    def _process_like_realtime(self, frame, frame_count):
        """Processa o frame exatamente como no realtime_all_in_one.py"""
        try:
            disp = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            face = detect_face(gray)
            
            emo_lbl, emo_p, emo_back = "...", 0.0, "none"
            ear = le = re = None
            thr_c = thr_o = None
            
            if face is not None:
                x, y, w, h = face
                cv2.rectangle(disp, (x, y), (x+w, y+h), (0, 255, 255), 2, cv2.LINE_AA)
                
                if self.fm is not None:
                    lm = landmarks_68(gray, face, self.fm)
                    
                    if lm is not None:
                        for p in lm.astype(int):
                            cv2.circle(disp, (p[0], p[1]), 1, (0, 0, 255), -1, cv2.LINE_AA)
                        
                        try:
                            roi_emo = frame[y:y+h, x:x+w]
                            emo_lbl, emo_p, emo_back = top_emotion(roi_emo, backend="fer")
                            put_txt(disp, f"{emo_lbl} {emo_p:.2f}", (x+4, max(18, y-6)), (0, 255, 180))
                        except:
                            emo_lbl, emo_p, emo_back = "erro", 0.0, "none"
                        
                        try:
                            ear, le, re = ear_from_landmarks(lm)
                            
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
            
            put_txt(disp, f"ID: desconhecido", (12, 28), (0, 255, 255))
            put_txt(disp, f"Emocao: {emo_lbl} ({emo_p:.2f}) [{emo_back}]", (12, 48), (0, 200, 255))
            
            if ear is not None:
                put_txt(disp, f"EAR: {ear:.3f}  Blinks: {self.blink_count}", (12, 68))
            
            put_txt(disp, "Micro-indice (0-1)", (12, 88))
            
            bar_width = 260
            bar_height = 10
            bar_x, bar_y = 12, 106
            
            cv2.rectangle(disp, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (60, 60, 60), 1, cv2.LINE_AA)
            cv2.rectangle(disp, (bar_x, bar_y), (bar_x + int(bar_width * self.micro_idx), bar_y + bar_height), (80, 200, 80), -1, cv2.LINE_AA)
            
            put_txt(disp, "Teclas: Q sair | B beep | D debug", (12, 132), (200, 200, 200), 0.6, 1)
            
            if ear is not None and thr_c is not None and le is not None and re is not None:
                if le < thr_c and re < thr_c:
                    cv2.rectangle(disp, (6, 6), (disp.shape[1]-6, disp.shape[0]-6), (0, 0, 255), 2, cv2.LINE_AA)
            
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
            
            put_txt(frame, "SISTEMA DE MICROEXPRESSOES - INICIANDO...", 
                   (50, 150), (0, 255, 255), 0.8, 2)
            put_txt(frame, "Aguarde o processamento inicial", 
                   (50, 200), (255, 255, 255), 0.5, 1)
            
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

print("http://localhost:5000")

import atexit
@atexit.register
def cleanup():
    processor.stop()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)