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
        
        # Flags para controle de carregamento
        self.models_loaded = False
        self.models_loading = False
        
        # Variáveis para tracking
        self.prev_lm = None
        self.micro_idx = 0.0
        self.blink_count = 0
        self.ear_ema = None
        
        # Inicializar função de emoção
        self.top_emotion = self._simple_emotion_detection
        
        # Iniciar câmera imediatamente
        self.start_camera()
        
        # Carregar modelos em segundo plano
        self.load_models_async()
        
    def start_camera(self):
        """Inicia apenas a câmera primeiro"""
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
            
            print("Câmera iniciada com sucesso!")
            return True
            
        except Exception as e:
            print(f"Erro ao iniciar câmera: {e}")
            return False

    def _simple_emotion_detection(self, face_roi):
        """Detecção simples de emoções baseada em características faciais"""
        try:
            # Análise básica baseada em formato do rosto
            height, width = face_roi.shape
            if height == 0 or width == 0:
                return "neutral", 0.5, "simple"
            
            # Calcular brilho médio (simulação de sorriso)
            brightness = np.mean(face_roi)
            
            # Calcular contraste (simulação de expressividade)
            contrast = np.std(face_roi)
            
            # Simular emoções baseadas em características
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
        """Carrega modelos em uma thread separada para não travar"""
        if self.models_loading:
            return
            
        self.models_loading = True
        print("Iniciando carregamento de modelos em background...")
        
        def load_models():
            try:
                # 1. Primeiro carrega modelo ID (mais rápido)
                self._load_id_model()
                
                # 2. Depois importa funções básicas
                self._import_realtime_functions()
                
                self.models_loaded = True
                print("✅ Modelos básicos carregados!")
                
            except Exception as e:
                print(f"❌ Erro ao carregar modelos: {e}")
                self.models_loaded = False
        
        # Executar em thread separada
        thread = threading.Thread(target=load_models)
        thread.daemon = True
        thread.start()

    def _load_id_model(self):
        """Carrega apenas o modelo de ID atualizado"""
        try:
            id_model_path = Path("models/id_lbph.xml")
            if id_model_path.exists():
                print("Carregando modelo de ID...")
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
        """Importa funções básicas sem TensorFlow"""
        try:
            import realtime_all_in_one as rt
            
            self.rt_module = rt
            
            # Importar apenas funções básicas
            self.detect_face = rt.detect_face
            self.facemark_lbf = rt.facemark_lbf
            self.landmarks_68 = rt.landmarks_68
            self.ear_from_landmarks = rt.ear_from_landmarks
            self.put_txt = rt.put_txt
            self.bar = rt.bar
            
            # Inicializar facemark
            self.fm = self.facemark_lbf() if hasattr(self, 'facemark_lbf') else None
            
            try:
                self.BlinkFSM = rt.BlinkFSM
                self.fsm = self.BlinkFSM(fps=30) if hasattr(self, 'BlinkFSM') else None
            except:
                print("BlinkFSM não disponível")
            
            # Tentar usar função de emoção do módulo, se disponível
            if hasattr(rt, 'top_emotion'):
                self.top_emotion = rt.top_emotion
                print("Usando função de emoção do módulo realtime_all_in_one")
            else:
                print("Usando função de emoção simplificada")
            
            print("Funções básicas importadas!")
            
        except Exception as e:
            print(f"Erro ao importar funções: {e}")
            self._setup_fallback_functions()

    def _setup_fallback_functions(self):
        """Setup de funções fallback"""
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
        # top_emotion já está definido no __init__

    def start_processing(self):
        """Inicia o processamento dos frames"""
        if self.running:
            return True
            
        try:
            self.running = True
            self.thread = threading.Thread(target=self._process_frames)
            self.thread.daemon = True
            self.thread.start()
            
            return True
            
        except Exception as e:
            print(f"Erro ao iniciar processamento: {e}")
            return False

    def _process_frames(self):
        """Processa os frames"""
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
                print(f"Erro no processamento: {e}")
                time.sleep(0.1)

    def _process_frame_simple(self, frame, frame_count):
        """Processa o frame de forma simplificada"""
        try:
            disp = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            face = self.detect_face(gray)
            
            # INICIALIZAR EMOÇÕES
            emo_lbl, emo_p, emo_back = "neutral", 0.5, "none"
            name_txt = "desconhecido"
            ear = le = re = None
            
            if face is not None:
                x, y, w, h = face
                cv2.rectangle(disp, (x, y), (x+w, y+h), (0, 255, 255), 2, cv2.LINE_AA)
                
                # DETECÇÃO DE EMOÇÕES - CORREÇÃO AQUI
                try:
                    face_roi = gray[y:y+h, x:x+w]
                    emo_lbl, emo_p, emo_back = self.top_emotion(face_roi)
                    
                    # SALVAR LOG DA EMOÇÃO DETECTADA (apenas a cada 30 frames para não sobrecarregar)
                    if frame_count % 30 == 0:
                        save_emotion_log(emo_lbl, emo_p, name_txt, self.micro_idx, self.blink_count)
                        
                except Exception as e:
                    print(f"Erro na detecção de emoções: {e}")
                    emo_lbl, emo_p, emo_back = "neutral", 0.5, "error"
                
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
            
            # Textos informativos - AGORA COM EMOÇÕES REAIS
            self.put_txt(disp, f"ID: {name_txt}", (12, 28), (0, 255, 255))
            self.put_txt(disp, f"Emocao: {emo_lbl} ({emo_p:.2f})", (12, 48), (0, 200, 255))
            
            if ear is not None:
                ear_display = self.ear_ema if self.ear_ema is not None else ear
                self.put_txt(disp, f"EAR: {ear_display:.3f}  Blinks: {self.blink_count}", (12, 68))
            
            model_status = "MODELOS CARREGANDO..." if not self.models_loaded else "SISTEMA ATIVO"
            status_color = (0, 200, 255) if not self.models_loaded else (0, 255, 0)
            self.put_txt(disp, model_status, (12, 88), status_color, 0.6, 1)
            
            return disp
            
        except Exception as e:
            print(f"Erro no processamento do frame: {e}")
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
        """Para o processamento"""
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()

# Função para salvar logs de emoções
def save_emotion_log(emotion, probability, user_id="desconhecido", micro_index=0.0, blink_count=0):
    """Salva o log de emoções no CSV"""
    try:
        log_path = Path(r"C:\Users\vitor\Downloads\Projeto_Pratico_Integrador_IA_6sem-melhorias_micro\Projeto_Pratico_Integrador_IA_6sem-melhorias_micro\logs\emotion_log.csv")
        
        # Criar diretório se não existir
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Dados do log
        log_data = {
            'timestamp': datetime.now().isoformat(),
            'id_name': user_id,
            'emotion': emotion,
            'prob': probability,
            'micro_index': micro_index,
            'blink_count': blink_count
        }
        
        # Salvar no CSV
        df = pd.DataFrame([log_data])
        
        if log_path.exists():
            df.to_csv(log_path, mode='a', header=False, index=False)
        else:
            df.to_csv(log_path, index=False)
            
        print(f"Log salvo: {emotion} ({probability:.2f})")
        
    except Exception as e:
        print(f"Erro ao salvar log: {e}")

# Funções para os logs
def load_emotion_logs():
    """Carrega os logs de emoções do arquivo CSV"""
    try:
        log_path = Path(r"C:\Users\vitor\Downloads\Projeto_Pratico_Integrador_IA_6sem-melhorias_micro\Projeto_Pratico_Integrador_IA_6sem-melhorias_micro\logs\emotion_log.csv")
        if log_path.exists():
            df = pd.read_csv(log_path)
            
            # CORREÇÃO: Usar parser ISO8601 para timestamps
            df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601', errors='coerce')
            
            # Remover linhas com timestamp inválido
            df = df.dropna(subset=['timestamp'])
            
            df['time_display'] = df['timestamp'].dt.strftime('%H:%M:%S')
            
            # Converter colunas numéricas
            df['prob'] = pd.to_numeric(df['prob'], errors='coerce')
            df['micro_index'] = pd.to_numeric(df['micro_index'], errors='coerce')
            df['blink_count'] = pd.to_numeric(df['blink_count'], errors='coerce')
            
            # Remover linhas com valores NaN
            df = df.dropna(subset=['prob', 'micro_index'])
            
            return df.to_dict('records')
        else:
            print("Arquivo emotion_log.csv não encontrado")
            return []
    except Exception as e:
        print(f"Erro ao carregar logs: {e}")
        return []

def get_emotion_stats():
    """Calcula estatísticas das emoções"""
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
        print(f"Erro ao calcular estatísticas: {e}")
        return {}

processor = RealtimeProcessor()

@app.route('/')
def index():
    if not processor.running:
        processor.start_processing()
    
    # Carregar estatísticas para a página inicial
    stats = get_emotion_stats()
    recent_logs = load_emotion_logs()
    
    # Pegar últimos 10 registros (mais recentes primeiro)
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
    """API para obter logs de emoções"""
    logs = load_emotion_logs()
    return jsonify(logs)

@app.route('/api/emotion_stats')
def get_emotion_stats_api():
    """API para obter estatísticas"""
    stats = get_emotion_stats()
    return jsonify(stats)

@app.route('/api/recent_logs')
def get_recent_logs():
    """API para obter logs recentes"""
    logs = load_emotion_logs()
    # Ordenar por timestamp (mais recentes primeiro) e pegar últimos 20
    if logs:
        logs = sorted(logs, key=lambda x: x.get('timestamp', ''), reverse=True)[:20]
    return jsonify(logs)

import atexit
@atexit.register
def cleanup():
    processor.stop()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)