
# micro_multi_run.py
# Runner unico para multiplas microexpressoes (carrega qualquer modelo *.joblib conhecido)
# Suporta: micro_smile_lr.joblib, micro_brow_raise_lr.joblib, micro_brow_frown_lr.joblib, micro_lip_press_lr.joblib
# - Usa LBF 68 pts (OpenCV)
# - Mostra barras de probabilidade e desenha pontos relevantes
#
# Uso:
#  python scripts\testedetreino\micro_multi_run.py --display_width 1280
#  (opcional) --beep --threshold 0.6

import argparse, time, urllib.request
from pathlib import Path
from collections import deque

import cv2, numpy as np

try:
    import joblib
except Exception:
    joblib = None

# assets
def _ensure(p: Path, url: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists(): urllib.request.urlretrieve(url, str(p))
    return p

def _haar_xml() -> Path:
    return _ensure(
        Path("data/cascades/haarcascade_frontalface_default.xml"),
        "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
    )

def _lbf_yaml() -> Path:
    return _ensure(
        Path("data/facemark/lbfmodel.yaml"),
        "https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml"
    )

def detect_biggest_face(gray):
    clf = cv2.CascadeClassifier(str(_haar_xml()))
    faces = clf.detectMultiScale(gray, 1.1, 5, minSize=(80,80))
    if len(faces)==0: return None
    return max(faces, key=lambda b:b[2]*b[3])

def facemark_lbf():
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "createFacemarkLBF"):
        raise SystemExit("Instale opencv-contrib-python (cv2.face nao encontrado).")
    fm = cv2.face.createFacemarkLBF()
    fm.loadModel(str(_lbf_yaml()))
    return fm

def landmarks_68(gray, rect, fm):
    (x,y,w,h) = rect
    ok, lms = fm.fit(gray, np.array([[x,y,w,h]]))
    if not ok or len(lms)==0: return None
    return lms[0].reshape(-1,2).astype(np.float32)

# indices iBUG
EYE_R = [36, 37, 38, 39, 40, 41]
EYE_L = [42, 43, 44, 45, 46, 47]
EYE_L_OUT = 36
EYE_R_OUT = 45
MOUTH_L = 48; MOUTH_R = 54; LIP_UP = 51; LIP_DN = 57
BROW_R_IN = 21; BROW_L_IN = 22

def _dist(a,b): return float(np.hypot(a[0]-b[0], a[1]-b[1]))

def compute_measures_all(lm):
    scale = _dist(lm[EYE_L_OUT], lm[EYE_R_OUT]) + 1e-6
    # olhos
    y_eye_R = float(np.mean(lm[EYE_R,1])); y_eye_L = float(np.mean(lm[EYE_L,1]))
    y_eye_mean = 0.5*(y_eye_R + y_eye_L)
    # boca
    mouth_w = _dist(lm[MOUTH_L], lm[MOUTH_R]) / scale
    mouth_h = _dist(lm[LIP_UP], lm[LIP_DN]) / scale
    cx = 0.5*(lm[MOUTH_L,0]+lm[MOUTH_R,0]); cy = 0.5*(lm[LIP_UP,1]+lm[LIP_DN,1])
    raise_L = (cy - lm[MOUTH_L,1]) / scale
    raise_R = (cy - lm[MOUTH_R,1]) / scale
    # sobrancelhas
    xR,yR = lm[BROW_R_IN]; xL,yL = lm[BROW_L_IN]
    brow_up_R = (y_eye_mean - yR)/scale
    brow_up_L = (y_eye_mean - yL)/scale
    brow_up_mean = 0.5*(brow_up_R + brow_up_L)
    brow_gap = abs(xL-xR)/scale
    sym = abs(brow_up_R - brow_up_L)
    return dict(
        # smile proxies
        mouth_w=mouth_w, mouth_h=mouth_h,
        raise_L=raise_L, raise_R=raise_R, retract_L=abs(lm[MOUTH_L,0]-cx)/scale, retract_R=abs(lm[MOUTH_R,0]-cx)/scale,
        # brow raise + frown
        brow_up_mean=brow_up_mean, brow_gap=brow_gap, brow_sym=sym
    )

# feature builders compatíveis com modelos
def build_feat_smile(win, base):
    if not win: return None
    d_raise = [0.5*((f['raise_L']-base.get('raise_L',0))+(f['raise_R']-base.get('raise_R',0))) for f in win]
    d_w = [(f['mouth_w']-base.get('mouth_w',0))/max(0.05, base.get('mouth_w',0.05)) for f in win]
    d_h = [(f['mouth_h']-base.get('mouth_h',0))/max(0.02, base.get('mouth_h',0.02)) for f in win]
    slope = (d_raise[-1]-d_raise[0])/max(1,len(d_raise)-1)
    v = np.array([float(np.mean(d_raise)), float(np.max(d_raise)), float(np.max(d_w)), float(np.max(d_h)), float(slope)], np.float32)
    return v.reshape(1,-1)

def build_feat_brow_raise(win, base):
    if not win: return None
    d_up = [(f['brow_up_mean']-base['brow_up_mean'])/max(0.02,base['brow_up_mean']) for f in win]
    sym = [f.get('brow_sym',0.0) for f in win]
    slope = (d_up[-1]-d_up[0]) / max(1, len(d_up)-1)
    v = np.array([float(np.mean(d_up)), float(np.max(d_up)), float(slope), float(np.mean(sym))], np.float32)
    return v.reshape(1,-1)

def build_feat_brow_frown(win, base):
    if not win: return None
    d_gap = [ (base['brow_gap']-f['brow_gap'])/max(0.01, base['brow_gap']) for f in win ]
    d_down = [ (base['brow_up_mean']-f['brow_up_mean'])/max(0.01, base['brow_up_mean']) for f in win ]
    slope = (d_down[-1]-d_down[0]) / max(1, len(d_down)-1)
    v = np.array([float(np.max(d_gap)), float(np.max(d_down)), float(slope)], np.float32)
    return v.reshape(1,-1)

def build_feat_lip_press(win, base):
    if not win: return None
    dh = [ (base['mouth_h']-f['mouth_h'])/max(0.01, base['mouth_h']) for f in win ]
    dw = [ (f['mouth_w']-base['mouth_w'])/max(0.01, base['mouth_w']) for f in win ]
    slope = (dh[-1]-dh[0]) / max(1, len(dh)-1)
    v = np.array([float(np.max(dh)), float(np.max(np.abs(dw))), float(slope)], np.float32)
    return v.reshape(1,-1)

BUILDERS = {
    "micro_smile_lr.joblib": ("smile", build_feat_smile),
    "micro_brow_raise_lr.joblib": ("brow_raise", build_feat_brow_raise),
    "micro_brow_frown_lr.joblib": ("brow_frown", build_feat_brow_frown),
    "micro_lip_press_lr.joblib": ("lip_press", build_feat_lip_press),
}

def _put(img, text, org, color=(0,255,255), scale=0.7, th=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)

def _beep():
    try:
        import winsound; winsound.Beep(1400, 80)
    except Exception:
        pass

def main():
    ap = argparse.ArgumentParser(description="Runner multiplo de microexpressoes")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--display_width", type=int, default=1280)
    ap.add_argument("--models_dir", type=str, default="models")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--beep", action="store_true")
    args = ap.parse_args()

    if joblib is None: raise SystemExit("Instale joblib.")

    mdir = Path(args.models_dir)
    loaded = []
    for fname, (tag, builder) in BUILDERS.items():
        p = mdir/fname
        if p.exists():
            pack = joblib.load(p)
            loaded.append((tag, pack, builder))
    if not loaded:
        raise SystemExit("Nenhum modelo conhecido encontrado em 'models/'. Treine primeiro.")

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened(): raise SystemExit("Webcam nao encontrada.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))

    fm = facemark_lbf()
    # histórico compartilhado
    winN = {}
    hist = {}
    smooth = {}
    ps = {}
    # baseline para cada modelo
    for tag, pack, _ in loaded:
        winN[tag] = int(pack.get("win", 9))
        hist[tag] = deque(maxlen=winN[tag])
        smooth[tag] = None
        ps[tag] = 0.0

    last_beep = {tag: 0 for tag,_,_ in loaded}

    while True:
        ok, frame = cap.read()
        if not ok: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        disp = frame.copy()
        face = detect_biggest_face(gray)

        if face is not None:
            lm = landmarks_68(gray, face, fm)
            if lm is not None:
                meas = compute_measures_all(lm)
                # desenha pontos basicos
                for idx in [BROW_R_IN, BROW_L_IN] + EYE_R + EYE_L + [MOUTH_L, MOUTH_R, LIP_UP, LIP_DN]:
                    p = tuple(np.int32(lm[idx]))
                    cv2.circle(disp, p, 1, (0,0,255), -1, cv2.LINE_AA)

                for tag, pack, builder in loaded:
                    hist[tag].append(meas)
                    if len(hist[tag]) >= max(5, winN[tag]//2):
                        v = builder(list(hist[tag]), pack["baseline"])
                        if v is not None:
                            vv = v
                            # suporta modelos com 'scaler' (ex.: micro_smile feito em outro script)
                            if "scaler" in pack and pack["scaler"] is not None:
                                vv = pack["scaler"].transform(v)
                            p = float(pack["clf"].predict_proba(vv)[0,1])
                            ps[tag] = p if smooth[tag] is None else 0.85*float(smooth[tag]) + 0.15*p
                            smooth[tag] = ps[tag]

        # HUD de barras
        x0,y0 = 12, 24
        for i,(tag,_,_) in enumerate(loaded):
            p = ps[tag]
            y = y0 + i*28
            cv2.rectangle(disp, (x0,y), (x0+240,y+16), (60,60,60), 1, cv2.LINE_AA)
            cv2.rectangle(disp, (x0, y), (x0+int(240*max(0,min(1,p))), y+16), (80,200,80), -1, cv2.LINE_AA)
            _put(disp, f"{tag}: {p:.2f}", (x0+250, y+14), (200,200,200), 0.6, 1)
            if p >= args.threshold and args.beep:
                now = time.time()
                if now - last_beep[tag] > 0.5:
                    _beep(); last_beep[tag] = now

        if args.display_width and disp.shape[1] != args.display_width:
            s = args.display_width/float(disp.shape[1])
            disp = cv2.resize(disp, (args.display_width, int(disp.shape[0]*s)), interpolation=cv2.INTER_NEAREST)

        cv2.putText(disp, "Q/ESC sair | threshold default 0.6", (12, disp.shape[0]-16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1, cv2.LINE_AA)
        cv2.imshow("micro_multi_run", disp)
        k = cv2.waitKey(1)&0xFF
        if k in (27, ord('q'), ord('Q')): break

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
