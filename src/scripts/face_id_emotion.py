# face_id_emotion.py (simples e robusto)
# Modos: collect | train | run
# - Detecta face com MediaPipe por padrão; se falhar/ausente, cai para Haar (baixa XML local).
# - Emoção: DeepFace pré-treinado. Identidade: LBPH (precisa coletar/treinar).
#
# Exemplo:
#   pip install opencv-contrib-python deepface numpy
#   (opcional) pip install mediapipe
#   python src/scripts/face_id_emotion.py collect --person "Gabriel" --samples 120
#   python src/scripts/face_id_emotion.py train
#   python src/scripts/face_id_emotion.py run --display_width 1280

import argparse, time, urllib.request, os
from pathlib import Path
import cv2
import numpy as np

# ---------- Fixo: cache do DeepFace fora de OneDrive/acentos ----------
os.environ.setdefault("DEEPFACE_HOME", r"C:\deepface_cache")
try:
    Path(os.environ["DEEPFACE_HOME"]).mkdir(parents=True, exist_ok=True)
except Exception:
    pass

# ---------- UI ----------
def put_text(img, text, org, scale=0.7, color=(255,255,255), thick=2):
    x,y = org
    cv2.putText(img, text, (x+1,y+1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thick+2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

def draw_bars(img, items, origin=(12,70), bar_w=300, bar_h=20, gap=8):
    x,y = origin
    for i,(label,p) in enumerate(items):
        y0 = y + i*(bar_h+gap)
        cv2.rectangle(img, (x, y0), (x+bar_w, y0+bar_h), (60,60,60), 1, cv2.LINE_AA)
        w = int(bar_w * max(0.0, min(1.0, p)))
        cv2.rectangle(img, (x, y0), (x+w, y0+bar_h), (40,180,60), -1, cv2.LINE_AA)
        put_text(img, f"{label}: {p:.2f}", (x+bar_w+12, y0+bar_h-4), scale=0.6)

# ---------- detecção de face ----------
def _detect_bbox_mediapipe(frame_bgr):
    """Tenta MediaPipe; se der QUALQUER erro (ex.: protobuf), retorna None (fallback: Haar)."""
    try:
        import mediapipe as mp
        if not hasattr(_detect_bbox_mediapipe, "_fd"):
            mp_fd = mp.solutions.face_detection
            _detect_bbox_mediapipe._fd = mp_fd.FaceDetection(model_selection=0, min_detection_confidence=0.5)
        fd = _detect_bbox_mediapipe._fd
        res = fd.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not res.detections:
            return None
        H,W = frame_bgr.shape[:2]
        d = res.detections[0].location_data.relative_bounding_box
        x, y, w, h = int(d.xmin*W), int(d.ymin*H), int(d.width*W), int(d.height*H)
        return (max(0,x), max(0,y), max(1,w), max(1,h))
    except Exception:
        return None

def _ensure_haar_xml() -> Path:
    """Baixa o haarcascade para um caminho local 'seguro' (sem acentos) se necessário."""
    local = Path("src/data/cascades/haarcascade_frontalface_default.xml")
    if local.exists():
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
    urllib.request.urlretrieve(url, str(local))
    return local

def _detect_bbox_haar(gray):
    xml_path = _ensure_haar_xml()
    clf = cv2.CascadeClassifier(str(xml_path))
    if clf.empty():
        return None
    faces = clf.detectMultiScale(gray, 1.1, 5, minSize=(80,80))
    if len(faces)==0: return None
    x,y,w,h = max(faces, key=lambda b:b[2]*b[3])
    return (x,y,w,h)

def detect_face_bbox(frame_bgr, gray):
    bb = _detect_bbox_mediapipe(frame_bgr)
    if bb is not None:
        return bb
    return _detect_bbox_haar(gray)

def crop_face(img, bbox, out_size=(160,160), gray=True):
    x,y,w,h = bbox
    x0,y0,x1,y1 = max(0,x), max(0,y), min(img.shape[1], x+w), min(img.shape[0], y+h)
    roi = img[y0:y1, x0:x1]
    if roi.size == 0: return None
    if gray and roi.ndim == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(roi, out_size, interpolation=cv2.INTER_AREA)

# ---------- identidade (LBPH) ----------
def get_lbph():
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise RuntimeError("cv2.face indisponível. Instale: pip install opencv-contrib-python")
    return cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=100.0)

def train_id(data_dir="src/data/idents", model_path="models/id_lbph.xml"):
    data_dir = Path(data_dir)
    classes = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    if not classes: raise SystemExit(f"Nenhuma pasta de pessoa em {data_dir}")
    X, y, names = [], [], []
    for idx, person_dir in enumerate(classes):
        names.append(person_dir.name)
        for p in list(person_dir.glob("*.png")) + list(person_dir.glob("*.jpg")):
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is None: continue
            X.append(im); y.append(idx)
    if not X: raise SystemExit("Nenhuma imagem para treino. Rode 'collect' antes.")
    recog = get_lbph(); recog.train(X, np.array(y))
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    recog.write(model_path)
    with open(Path(model_path).with_suffix(".names.txt"), "w", encoding="utf-8") as f:
        for i,n in enumerate(names): f.write(f"{i}\t{n}\n")
    print(f"[OK] Identidade treinada: {model_path}")

def load_id(model_path="models/id_lbph.xml"):
    recog = get_lbph(); recog.read(model_path)
    names = {}
    names_path = Path(model_path).with_suffix(".names.txt")
    if names_path.exists():
        for line in names_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                k,v = line.split("\t",1); names[int(k)] = v
    return recog, names

# ---------- emoção (DeepFace) — compatível com versões com/sem 'prog_bar' ----------
def analyze_emotion(bgr_face):
    try:
        from deepface import DeepFace
    except Exception as e:
        print("[DeepFace] import ERROR:", repr(e))
        return ("(erro deepface - veja console)", 0.0, [])

    kwargs = dict(actions=['emotion'], enforce_detection=False, detector_backend='opencv')
    try:
        out = DeepFace.analyze(bgr_face, **kwargs)                 
    except TypeError:
        try:
            out = DeepFace.analyze(bgr_face, prog_bar=False, **kwargs)  
        except Exception as e2:
            print("[DeepFace] analyze ERROR:", repr(e2))
            return ("(erro deepface - veja console)", 0.0, [])
    except Exception as e:
        print("[DeepFace] analyze ERROR:", repr(e))
        return ("(erro deepface - veja console)", 0.0, [])

    if isinstance(out, list):
        out = out[0]
    emo = out.get('emotion', {})
    if not emo:
        return ("...", 0.0, [])
    labels, vals = zip(*emo.items())
    vals = np.maximum(np.array(vals, dtype=np.float32), 0)
    probs = vals / (vals.sum() + 1e-8)
    order = list(np.argsort(probs)[::-1])
    top3 = [(labels[i], float(probs[i])) for i in order[:3]]
    return (top3[0][0], top3[0][1], top3)

# ---------- modos ----------
def do_collect(args):
    out_dir = Path("src/data/idents") / args.person
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened(): raise SystemExit("Webcam não encontrada.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))

    saved = 0
    while saved < args.samples:
        ok, frame = cap.read()
        if not ok: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bbox = detect_face_bbox(frame, gray)
        disp = frame.copy()
        if bbox:
            x,y,w,h = bbox
            cv2.rectangle(disp, (x,y), (x+w,y+h), (0,255,255), 2, cv2.LINE_AA)
            face = crop_face(frame, bbox, (160,160), gray=True)
            if face is not None and (saved==0 or saved % max(1,args.step)==0):
                path = out_dir / f"{args.person}_{int(time.time())}_{saved:04d}.png"
                cv2.imwrite(str(path), face); saved += 1
        put_text(disp, f"Pessoa: {args.person} | salvos {saved}/{args.samples} | ESC sai", (12,28))
        cv2.imshow("Coleta de rostos", disp)
        if (cv2.waitKey(1) & 0xFF) == 27: break
    cap.release(); cv2.destroyAllWindows()
    print(f"[OK] Coleta finalizada em {out_dir} ({saved} imgs).")

def do_train(args):
    train_id(data_dir="src/data/idents", model_path="models/id_lbph.xml")

def do_run(args):
    recog = None; id_names = {}
    id_model_path = Path("models/id_lbph.xml")
    if id_model_path.exists():
        try: recog, id_names = load_id(str(id_model_path))
        except Exception as e: print("[WARN] Falha ao carregar modelo de identidade:", e)

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened(): raise SystemExit("Webcam não encontrada.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))

    i = 0
    last_emo = ("...", 0.0, [])
    while True:
        ok, frame = cap.read()
        if not ok: break
        i += 1
        disp = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bbox = detect_face_bbox(frame, gray)

        name_txt = "desconhecido"
        if bbox:
            x,y,w,h = bbox
            cv2.rectangle(disp, (x,y), (x+w,y+h), (0,255,255), 2, cv2.LINE_AA)

            if recog is not None:
                face_gray = crop_face(frame, bbox, (160,160), gray=True)
                if face_gray is not None:
                    pid, conf = recog.predict(face_gray)
                    if conf < args.id_threshold and pid in id_names:
                        name_txt = f"{id_names[pid]} (conf={conf:.1f})"
                    else:
                        name_txt = f"desconhecido (conf={conf:.1f})"

            if i % max(1, args.emo_stride) == 0:
                face_bgr = crop_face(frame, bbox, (256,256), gray=False)
                if face_bgr is not None:
                    label, prob, top3 = analyze_emotion(face_bgr)
                    last_emo = (label, prob, top3)

        put_text(disp, f"ID: {name_txt}", (12,28), color=(0,255,255))
        emo_label, emo_prob, emo_top3 = last_emo
        put_text(disp, f"Emocao: {emo_label} ({emo_prob:.2f})", (12,52), color=(0,200,255))
        if emo_top3:
            draw_bars(disp, emo_top3, origin=(12,66), bar_w=320, bar_h=18, gap=6)

        if args.display_width and disp.shape[1] != args.display_width:
            s = args.display_width / float(disp.shape[1])
            disp = cv2.resize(disp, (args.display_width, int(disp.shape[0]*s)), interpolation=cv2.INTER_NEAREST)

        cv2.imshow("ID + Emoção (Q sai)", disp)
        if (cv2.waitKey(1) & 0xFF) == ord('q'): break

    cap.release(); cv2.destroyAllWindows()

# ---------- CLI ----------
def main():
    p = argparse.ArgumentParser(description="Coletar -> Treinar ID -> Rodar (Emoção pré-treinada).")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="Coletar imagens para uma pessoa")
    c.add_argument("--person", required=True)
    c.add_argument("--samples", type=int, default=100)
    c.add_argument("--step", type=int, default=1, help="salva 1 a cada N frames")
    c.add_argument("--cam", type=int, default=0)
    c.add_argument("--width", type=int, default=1280)
    c.add_argument("--height", type=int, default=720)
    c.add_argument("--fps", type=int, default=30)
    c.set_defaults(func=do_collect)

    t = sub.add_parser("train", help="Treinar LBPH com as imagens coletadas")
    t.set_defaults(func=do_train)

    r = sub.add_parser("run", help="Rodar em tempo real: Emoção pré-treinada + Identidade (se existir)")
    r.add_argument("--cam", type=int, default=0)
    r.add_argument("--width", type=int, default=1280)
    r.add_argument("--height", type=int, default=720)
    r.add_argument("--fps", type=int, default=30)
    r.add_argument("--display_width", type=int, default=1280)
    r.add_argument("--id_threshold", type=float, default=80.0)
    r.add_argument("--emo_stride", type=int, default=2)
    r.set_defaults(func=do_run)

    args = p.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
