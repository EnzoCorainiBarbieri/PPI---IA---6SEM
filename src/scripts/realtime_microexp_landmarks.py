import argparse, os, urllib.request
from pathlib import Path
import cv2, numpy as np

os.environ.setdefault("DEEPFACE_HOME", r"C:\deepface_cache")
try: Path(os.environ["DEEPFACE_HOME"]).mkdir(parents=True, exist_ok=True)
except: pass

def _ensure(p: Path, url: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists(): urllib.request.urlretrieve(url, str(p))
    return p

def _haar_xml() -> Path:
    return _ensure(Path("src/data/cascades/haarcascade_frontalface_default.xml"),
                   "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml")
def _lbf_yaml() -> Path:
    return _ensure(Path("src/data/facemark/lbfmodel.yaml"),
                   "https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml")

def detect_face(gray):
    clf = cv2.CascadeClassifier(str(_haar_xml()))
    faces = clf.detectMultiScale(gray, 1.1, 5, minSize=(80,80))
    if len(faces)==0: return None
    return max(faces, key=lambda b:b[2]*b[3])

class LandmarkDetector:
    def __init__(self):
        self.mode=None; self.mesh=None; self.fm=None; self.mp=None; self.draw=None; self.styles=None
        try:
            import mediapipe as mp
            self.mp = mp
            self.mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1,
                refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5
            )
            self.draw = mp.solutions.drawing_utils
            self.styles = mp.solutions.drawing_styles
            self.mode="mesh"   # ~468/478 pts
        except Exception:
            self.mode=None
        if self.mode is None:
            if not hasattr(cv2, "face") or not hasattr(cv2.face, "createFacemarkLBF"):
                raise RuntimeError("Instale mediapipe ou opencv-contrib-python")
            self.fm=cv2.face.createFacemarkLBF()
            self.fm.loadModel(str(_lbf_yaml()))
            self.mode="lbf"    # 68 pts

    def run(self, frame_bgr, gray, bbox):
        if self.mode=="mesh":
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self.mesh.process(rgb)
            if not res.multi_face_landmarks: return None, None
            lm = res.multi_face_landmarks[0]
            # desenha malha e contornos para ficar visivel "rosto todo"
            self.draw.draw_landmarks(
                frame_bgr, lm,
                self.mp.solutions.face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.styles.get_default_face_mesh_tesselation_style()
            )
            self.draw.draw_landmarks(
                frame_bgr, lm,
                self.mp.solutions.face_mesh.FACEMESH_LIPS,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.styles.get_default_face_mesh_contours_style()
            )
            self.draw.draw_landmarks(
                frame_bgr, lm,
                self.mp.solutions.face_mesh.FACEMESH_LEFT_EYE,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.styles.get_default_face_mesh_contours_style()
            )
            self.draw.draw_landmarks(
                frame_bgr, lm,
                self.mp.solutions.face_mesh.FACEMESH_RIGHT_EYE,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.styles.get_default_face_mesh_contours_style()
            )
            h,w = gray.shape[:2]
            pts = np.array([[int(p.x*w), int(p.y*h)] for p in lm.landmark], dtype=np.int32)
            return pts, "mesh"
        else:
            x,y,w,h = bbox
            rect = np.array([[x,y,w,h]])
            ok, landmarks = self.fm.fit(gray, rect)
            if ok and len(landmarks)>0:
                pts = landmarks[0].reshape(-1,2).astype(np.int32)
                for (px,py) in pts: cv2.circle(frame_bgr,(px,py),1,(0,0,255),-1,cv2.LINE_AA)
                return pts, "lbf"
            return None, "lbf"

def get_lbph():
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise RuntimeError("Instale opencv-contrib-python")
    return cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=100.0)

def load_id_model(path_xml):
    recog = get_lbph(); recog.read(path_xml)
    names = {}
    p = Path(path_xml).with_suffix(".names.txt")
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                k,v = line.split("\t",1); names[int(k)] = v
    return recog, names

_emoback = None
def emotion_label(face_bgr):
    """DeepFace -> FER -> mensagem; usa detector_backend='skip' p/ evitar Haar."""
    global _emoback
    if _emoback != "fer":
        try:
            from deepface import DeepFace
            kw = dict(actions=['emotion'], enforce_detection=False, detector_backend='skip')
            try: out = DeepFace.analyze(face_bgr, **kw)
            except TypeError: out = DeepFace.analyze(face_bgr, prog_bar=False, **kw)
            d = out[0] if isinstance(out, list) else out
            emo = d.get("emotion", {})
            if emo:
                labels, vals = zip(*emo.items())
                vals = np.maximum(np.array(vals, np.float32), 0); p = vals/(vals.sum()+1e-8)
                i = int(np.argmax(p)); _emoback = "deepface"
                return labels[i], float(p[i])
        except Exception:
            _emoback = "fer"
    if _emoback == "fer":
        try:
            from fer import FER
            det = getattr(emotion_label, "_fer", None)
            if det is None:
                det = FER(mtcnn=False); emotion_label._fer = det
            top = det.top_emotion(face_bgr)
            if top and isinstance(top, tuple): return top[0], float(top[1])
        except Exception:
            _emoback = None
    return "(instale deepface ou fer)", 0.0

def put_txt(img, s, org, col=(255,255,255), scale=0.7, th=2):
    x,y = org
    cv2.putText(img, s, (x+1,y+1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), th+2, cv2.LINE_AA)
    cv2.putText(img, s, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)

def bar(img, val, org=(12,88), w=320, h=16):
    x,y = org
    cv2.rectangle(img, (x,y), (x+w,y+h), (60,60,60), 1, cv2.LINE_AA)
    cv2.rectangle(img, (x,y), (x+int(w*max(0,min(1,val))), y+h), (40,180,60), -1, cv2.LINE_AA)

def main():
    ap = argparse.ArgumentParser(description="ID + Emocao + Landmarks + Micro-movimento (sem acento).")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--display_width", type=int, default=1280)
    ap.add_argument("--id_model", type=str, default="models/id_lbph.xml")
    ap.add_argument("--id_threshold", type=float, default=80.0)
    ap.add_argument("--mode", choices=["pontos","mapa"], default="pontos")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened(): raise SystemExit("Webcam nao encontrada.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))

    recog = names = None
    if args.id_model and Path(args.id_model).exists():
        try: recog, names = load_id_model(args.id_model)
        except Exception as e: print("[WARN] modelo ID:", e)

    lmd = LandmarkDetector()
    prev_gray = None
    prev_pts = None
    micro_idx = 0.0
    emo_cache = ("...",0.0)

    while True:
        ok, frame = cap.read()
        if not ok: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        disp = frame.copy()

        bbox = detect_face(gray)
        name_txt = "treine ID (collect + train)" if recog is None else "desconhecido"

        if bbox is not None:
            x,y,w,h = bbox
            cv2.rectangle(disp, (x,y), (x+w,y+h), (0,255,255), 2, cv2.LINE_AA)

            lm, mode_used = lmd.run(disp, gray, bbox)  # desenha se mesh
            if lm is not None and mode_used == "lbf":
                for (px,py) in np.asarray(lm, int):
                    cv2.circle(disp, (px,py), 1, (0,0,255), -1, cv2.LINE_AA)

            if recog is not None:
                face_id = cv2.resize(gray[y:y+h, x:x+w], (160,160), interpolation=cv2.INTER_AREA)
                pid, conf = recog.predict(face_id)
                if conf < args.id_threshold and names and pid in names:
                    name_txt = f"{names[pid]} (conf={conf:.1f})"
                else:
                    name_txt = f"desconhecido (conf={conf:.1f})"

            face_emo = cv2.resize(frame[y:y+h, x:x+w], (256,256), interpolation=cv2.INTER_AREA)
            emo_cache = emotion_label(face_emo)

            if lm is not None:
                cur = lm.astype(np.float32)
                if prev_pts is not None and prev_pts.shape == cur.shape:
                    diff = (cur - prev_pts)
                    mag = np.linalg.norm(diff, axis=1)
                    if args.mode == "pontos":
                        for (p,d,m) in zip(cur.astype(int), diff, mag):
                            p0 = (int(p[0]-d[0]), int(p[1]-d[1]))
                            p1 = (int(p[0]), int(p[1]))
                            col = (0,0,255) if m>0.8 else (50,200,50)
                            cv2.arrowedLine(disp, p0, p1, col, 1, cv2.LINE_AA, tipLength=0.3)
                    else:
                        roi0 = prev_gray[y:y+h, x:x+w]; roi1 = gray[y:y+h, x:x+w]
                        if roi0.shape == roi1.shape and roi0.size>0:
                            flow = cv2.calcOpticalFlowFarneback(roi0, roi1, None, 0.5, 3, 21, 3, 5, 1.2, 0)
                            mag_d, _ = cv2.cartToPolar(flow[...,0], flow[...,1])
                            m_norm = np.clip(mag_d/3.0, 0, 1)
                            heat = cv2.applyColorMap((m_norm*255).astype(np.uint8), cv2.COLORMAP_JET)
                            disp[y:y+h, x:x+w] = cv2.addWeighted(disp[y:y+h, x:x+w], 0.6, heat, 0.4, 0)
                    mi = float(mag.mean()) if mag.size else 0.0
                    micro_idx = 0.9*micro_idx + 0.1*min(mi/3.0, 1.0)
                prev_pts = cur
        else:
            prev_pts = None
            micro_idx = 0.95*micro_idx

        prev_gray = gray.copy()

        put_txt(disp, f"ID: {name_txt}", (12,28), (0,255,255))
        el, ep = emo_cache
        put_txt(disp, f"Emocao: {el} ({ep:.2f})", (12,48), (0,200,255))
        put_txt(disp, "Micro-indice (0-1): media do deslocamento dos pontos faciais entre quadros", (12,68))
        bar(disp, micro_idx, org=(12,86), w=320, h=16)
        put_txt(disp, "Teclas: Q/ESC = sair | T = alternar pontos/mapa", (12,110), (200,200,200), 0.6, 1)

        if args.display_width and disp.shape[1] != args.display_width:
            s = args.display_width / float(disp.shape[1])
            disp = cv2.resize(disp, (args.display_width, int(disp.shape[0]*s)), interpolation=cv2.INTER_NEAREST)

        cv2.imshow("Micro-Expressoes: Pontos e Movimento", disp)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord('q'), 27): break
        if k in (ord('t'), ord('T')): args.mode = "mapa" if args.mode=="pontos" else "pontos"

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
