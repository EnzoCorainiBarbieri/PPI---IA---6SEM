from flask import Flask, render_template, Response, jsonify
import cv2
import threading
import time
import sys
import os
import pandas as pd
from pathlib import Path
import json
from datetime import datetime
import numpy as np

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
        self.fm = None
        self.fsm = None
        
        self.models_loaded = False
        self.models_loading = False
        
        self.prev_lm = None
        self.micro_idx = 0.0
        self.blink_count = 0
        self.ear_ema = None
        
        self.top_emotion = self._simple_emotion_detection
        
        self.current_emotion = {
            'emotion': 'neutral',
            'probability': 0.5,
            'method': 'none',
            'timestamp': datetime.now().isoformat()
        }
        
        self.start_camera()
        self.load_models_async()
        
    def start_camera(self):
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                return False
                
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            return True
            
        except Exception as e:
            return False

    def _simple_emotion_detection(self, face_roi):
        try:
            height, width = face_roi.shape
            if height == 0 or width == 0:
                return "neutral", 0.5, "simple"
            
            brightness = np.mean(face_roi)
            contrast = np.std(face_roi)
            
            if brightness > 150 and contrast > 50:
                return "happy", 0.7, "simple"
            elif brightness < 100 and contrast < 30:
                return "sad", 0.6, "simple"
            elif contrast > 60:
                return "surprise", 0.65, "simple"
            elif brightness > 140 and contrast > 40:
                return "happy", 0.6, "simple"
            else:
                return "neutral", 0.8, "simple"
                
        except Exception as e:
            return "neutral", 0.5, "error"

    def load_models_async(self):
        if self.models_loading:
            return
            
        self.models_loading = True
        
        def load_models():
            try:
                self._load_id_model()
                self._import_realtime_functions()
                self.models_loaded = True
                
            except Exception as e:
                self.models_loaded = False
            finally:
                self.models_loading = False
        
        thread = threading.Thread(target=load_models)
        thread.daemon = True
        thread.start()

    def _load_id_model(self):
        try:
            possible_paths = [
                Path("models/id_lbph.xml"),
                Path("id_lbph.xml"),
                Path(r"C:\Users\vitor\Downloads\Projeto_Pratico_Integrador_IA_6sem-melhorias_micro\Projeto_Pratico_Integrador_IA_6sem-melhorias_micro\models\id_lbph.xml")
            ]
            
            model_path = None
            for path in possible_paths:
                if path.exists():
                    model_path = path
                    break
            
            if model_path is None:
                self.id_model = None
                return

            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.read(str(model_path))
            self.id_model = recognizer
            
            self._load_id_names()
            
        except Exception as e:
            self.id_model = None

    def _load_id_names(self):
        try:
            possible_name_paths = [
                Path("models/id_lbph.names.txt"),
                Path("id_lbph.names.txt"),
                Path(r"C:\Users\vitor\Downloads\Projeto_Pratico_Integrador_IA_6sem-melhorias_micro\Projeto_Pratico_Integrador_IA_6sem-melhorias_micro\models\id_lbph.names.txt")
            ]
            
            names_path = None
            for path in possible_name_paths:
                if path.exists():
                    names_path = path
                    break
            
            if names_path is None:
                self.id_names = {}
                return

            self.id_names = {}
            with open(names_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if line:
                        parts = line.split("\t", 1)
                        if len(parts) == 2:
                            try:
                                id_num = int(parts[0])
                                name = parts[1].strip()
                                self.id_names[id_num] = name
                            except ValueError:
                                print(f"ID inválido na linha {line_num}: {parts[0]}")
            
            
        except Exception as e:
            self.id_names = {}

    def _import_realtime_functions(self):
        try:
            import realtime_all_in_one as rt
            
            self.rt_module = rt
            
            self.detect_face = rt.detect_face
            self.facemark_lbf = rt.facemark_lbf
            self.landmarks_68 = rt.landmarks_68
            self.ear_from_landmarks = rt.ear_from_landmarks
            self.put_txt = rt.put_txt
            self.bar = rt.bar
            
            self.fm = self.facemark_lbf() if hasattr(self, 'facemark_lbf') else None
            
            try:
                self.BlinkFSM = rt.BlinkFSM
                self.fsm = self.BlinkFSM(fps=30) if hasattr(self, 'BlinkFSM') else None
            except:
                print("BlinkFSM não disponível")
            
            if hasattr(rt, 'top_emotion'):
                self.top_emotion = rt.top_emotion
            else:
                print("Usando função de emoção simplificada")
            
        except Exception as e:
            self._setup_fallback_functions()

    def _setup_fallback_functions(self):
        def fallback_detect_face(gray):
            try:
                face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(100, 100))
                return faces[0] if len(faces) > 0 else None
            except:
                return None
        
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

    def start_processing(self):
        if self.running:
            return True
            
        try:
            self.running = True
            self.thread = threading.Thread(target=self._process_frames)
            self.thread.daemon = True
            self.thread.start()
            return True
            
        except Exception as e:
            return False

    def _process_frames(self):
        frame_count = 0
        
        while self.running:
            try:
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    processed = self._process_frame_simple(frame, frame_count)
                    frame_count += 1
                    
                    with self.lock:
                        self.processed_frame = processed
                else:
                    time.sleep(0.033)
                    
            except Exception as e:
                time.sleep(0.1)

    def _preprocess_face(self, face_roi):
        try:
            # Garantir que a ROI não está vazia
            if face_roi.size == 0:
                return None
                
            # Redimensionar para tamanho padrão
            face_resized = cv2.resize(face_roi, (100, 100), interpolation=cv2.INTER_AREA)
            
            # Equalização de histograma para melhorar contraste
            face_equalized = cv2.equalizeHist(face_resized)
            
            # Filtro Gaussiano para reduzir ruído
            face_filtered = cv2.GaussianBlur(face_equalized, (3, 3), 0)
            
            # Normalização
            face_normalized = cv2.normalize(face_filtered, None, 0, 255, cv2.NORM_MINMAX)
            
            return face_normalized
            
        except Exception as e:
            return None

    def _process_frame_simple(self, frame, frame_count):
        try:
            disp = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            face = self.detect_face(gray)
            
            emo_lbl, emo_p, emo_back = "neutral", 0.5, "none"
            name_txt = "desconhecido"
            confidence = 0.0
            ear = le = re = None
            
            self.micro_idx = frame_count / 100.0
            
            if face is not None:
                x, y, w, h = face
                cv2.rectangle(disp, (x, y), (x+w, y+h), (0, 255, 255), 2, cv2.LINE_AA)
                
                try:
                    face_roi = gray[y:y+h, x:x+w]
                    emo_lbl, emo_p, emo_back = self.top_emotion(face_roi)
                    
                    self.current_emotion = {
                        'emotion': emo_lbl,
                        'probability': float(emo_p),
                        'method': emo_back,
                        'timestamp': datetime.now().isoformat()
                    }
                    
                    if frame_count % 30 == 0:
                        save_emotion_log(emo_lbl, emo_p, name_txt, self.micro_idx, self.blink_count)
                        
                except Exception as e:
                    emo_lbl, emo_p, emo_back = "neutral", 0.5, "error"
                    self.current_emotion = {
                        'emotion': 'neutral',
                        'probability': 0.5,
                        'method': 'error',
                        'timestamp': datetime.now().isoformat()
                    }
                
                # RECONHECIMENTO FACIAL MELHORADO
                if self.id_model is not None:
                    try:
                        face_roi = gray[y:y+h, x:x+w]
                        
                        # Pré-processamento avançado
                        processed_face = self._preprocess_face(face_roi)
                        
                        if processed_face is not None:
                            pid, conf = self.id_model.predict(processed_face)
                            confidence = conf
                                                        
                            threshold_high_confidence = 60   
                            threshold_medium_confidence = 80 
                            threshold_low_confidence = 100   
                            
                            if conf < threshold_high_confidence:
                                if pid in self.id_names:
                                    name_txt = f"{self.id_names[pid]} ({conf:.1f})"
                                else:
                                    name_txt = f"ID{pid} ({conf:.1f})"
                                    
                            elif conf < threshold_medium_confidence:
                                if pid in self.id_names:
                                    name_txt = f"{self.id_names[pid]} ({conf:.1f})"
                                else:
                                    name_txt = f"desconhecido ({conf:.1f})"
                                    
                            elif conf < threshold_low_confidence:
                                if pid in self.id_names:
                                    name_txt = f"{self.id_names[pid]} ({conf:.1f})"
                                else:
                                    name_txt = f"desconhecido ({conf:.1f})"
                            else:
                                name_txt = f"desconhecido ({conf:.1f})"
                                
                    except Exception as e:
                        name_txt = "erro_reconhecimento"
                
                if self.fm is not None:
                    try:
                        lm = self.landmarks_68(gray, face, self.fm)
                        
                        if lm is not None:
                            for p in lm.astype(int):
                                cv2.circle(disp, (p[0], p[1]), 1, (0, 0, 255), -1, cv2.LINE_AA)
                            
                            try:
                                ear, le, re = self.ear_from_landmarks(lm)
                                
                                if ear is not None:
                                    self.ear_ema = ear if self.ear_ema is None else (0.7 * self.ear_ema + 0.3 * ear)
                                
                                if self.fsm is not None and ear is not None:
                                    thr_c, thr_o, added = self.fsm.update(ear, le, re, w)
                                    if added:
                                        self.blink_count += 1
                                
                            except Exception as e:
                                pass
                                
                    except Exception as e:
                        pass
            
            # Atualiza o display
            self.put_txt(disp, f"ID: {name_txt}", (12, 28), (0, 255, 255))
            self.put_txt(disp, f"Emocao: {emo_lbl} ({emo_p:.2f})", (12, 48), (0, 200, 255))
            
            if ear is not None:
                ear_display = self.ear_ema if self.ear_ema is not None else ear
                self.put_txt(disp, f"EAR: {ear_display:.3f}  Blinks: {self.blink_count}", (12, 68))
            
            # Status do sistema
            if not self.models_loaded:
                model_status = "MODELOS CARREGANDO..."
                status_color = (0, 200, 255)
            elif self.id_model is None:
                model_status = "MODELO ID NAO CARREGADO"
                status_color = (0, 100, 255)
            else:
                model_status = f"SISTEMA ATIVO - {len(self.id_names)} PESSOAS"
                status_color = (0, 255, 0)
                
            self.put_txt(disp, model_status, (12, 88), status_color, 0.6, 1)
            
            return disp
            
        except Exception as e:
            return frame

    def get_frame(self):
        with self.lock:
            if self.processed_frame is not None:
                try:
                    _, jpeg = cv2.imencode('.jpg', self.processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    return jpeg.tobytes()
                except Exception as e:
                    print(f"Erro ao codificar frame: {e}")
            
            return self._get_fallback_frame()

    def _get_fallback_frame(self):
        try:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            
            self.put_txt(frame, "INICIANDO CAMERA...", 
                       (50, 150), (0, 255, 255), 0.8, 2)
            
            if self.models_loading and not self.models_loaded:
                self.put_txt(frame, "Carregando modelos...", 
                           (50, 200), (0, 200, 255), 0.6, 1)
            
            _, jpeg = cv2.imencode('.jpg', frame)
            return jpeg.tobytes()
        except:
            return None

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()

def save_emotion_log(emotion, probability, user_id="desconhecido", micro_index=0.0, blink_count=0):
    try:
        log_path = Path("logs/emotion_log.csv")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_data = {
            'timestamp': datetime.now().isoformat(),
            'id_name': user_id,
            'emotion': emotion,
            'prob': probability,
            'micro_index': micro_index,
            'blink_count': blink_count
        }
        df = pd.DataFrame([log_data])

        if log_path.exists():
            df.to_csv(log_path, mode='a', header=False, index=False)
        else:
            df.to_csv(log_path, index=False)
            
        
    except Exception as e:
        print(f"Erro ao salvar log: {e}")

def load_emotion_logs():
    try:
        log_path = Path("logs/emotion_log.csv")
        if log_path.exists():
            df = pd.read_csv(log_path)
            df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601', errors='coerce')
            df = df.dropna(subset=['timestamp'])
            df['time_display'] = df['timestamp'].dt.strftime('%H:%M:%S')
            df['prob'] = pd.to_numeric(df['prob'], errors='coerce')
            df['micro_index'] = pd.to_numeric(df['micro_index'], errors='coerce')
            df['blink_count'] = pd.to_numeric(df['blink_count'], errors='coerce')
            df = df.dropna(subset=['prob', 'micro_index'])
            
            return df.to_dict('records')
        else:
            return []
    except Exception as e:
        return []

def get_emotion_stats():
    try:
        logs = load_emotion_logs()
        if not logs:
            return {}
        
        df = pd.DataFrame(logs)
        stats = {
            'total_detections': len(logs),
            'emotion_counts': df['emotion'].value_counts().to_dict(),
            'most_common_emotion': df['emotion'].mode().iloc[0] if not df['emotion'].mode().empty else 'N/A',
            'avg_probability': float(df['prob'].mean()),
            'unique_users': df['id_name'].nunique()
        }
        return stats
    except Exception as e:
        return {}

processor = RealtimeProcessor()

@app.route('/')
def index():
    if not processor.running:
        processor.start_processing()
    stats = get_emotion_stats()
    recent_logs = load_emotion_logs()
    
    if recent_logs:
        recent_logs = sorted(recent_logs, key=lambda x: x.get('timestamp', ''), reverse=True)[:10]
    
    return render_template('index.html', stats=stats, recent_logs=recent_logs)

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

@app.route('/api/emotion_logs')
def get_emotion_logs():
    logs = load_emotion_logs()
    return jsonify(logs)

@app.route('/api/emotion_stats')
def get_emotion_stats_api():
    stats = get_emotion_stats()
    return jsonify(stats)

@app.route('/api/recent_logs')
def get_recent_logs():
    logs = load_emotion_logs()
    if logs:
        logs = sorted(logs, key=lambda x: x.get('timestamp', ''), reverse=True)[:20]
    return jsonify(logs)

@app.route('/api/current_metrics')
def get_current_metrics():
    try:
        metrics = {
            'blink_count': processor.blink_count,
            'micro_index': processor.micro_idx,
            'ear_value': processor.ear_ema if processor.ear_ema else 0.0,
            'models_loaded': processor.models_loaded,
            'models_loading': processor.models_loading,
            'system_active': processor.running
        }
        return jsonify(metrics)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/live_emotion')
def get_live_emotion():
    try:
        current_emotion = getattr(processor, 'current_emotion', {
            'emotion': 'neutral', 
            'probability': 0.5,
            'method': 'none',
            'timestamp': datetime.now().isoformat()
        })
        return jsonify(current_emotion)
    except Exception as e:
        return jsonify({
            'emotion': 'neutral', 
            'probability': 0.5, 
            'method': 'error',
            'timestamp': datetime.now().isoformat()
        })

@app.route('/api/system_status')
def get_system_status():
    try:
        status = {
            'camera_active': processor.cap.isOpened() if processor.cap else False,
            'processing_active': processor.running,
            'models_loaded': processor.models_loaded,
            'models_loading': processor.models_loading,
            'frame_rate': 30,
            'resolution': '1280x720',
            'timestamp': datetime.now().isoformat()
        }
        return jsonify(status)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/model_status')
def get_model_status():
    try:
        status = {
            'models_loaded': processor.models_loaded,
            'models_loading': processor.models_loading,
            'id_model_loaded': processor.id_model is not None,
            'registered_users': len(processor.id_names),
            'registered_names': list(processor.id_names.values()),
            'facemark_loaded': processor.fm is not None,
            'blink_detector_loaded': processor.fsm is not None
        }
        return jsonify(status)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/reload_models')
def reload_models():
    try:
        processor.models_loaded = False
        processor.models_loading = False
        processor.id_model = None
        processor.id_names = {}
        processor.load_models_async()
        return jsonify({'status': 'success', 'message': 'Recarregando modelos...'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

import atexit
@atexit.register
def cleanup():
    processor.stop()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)