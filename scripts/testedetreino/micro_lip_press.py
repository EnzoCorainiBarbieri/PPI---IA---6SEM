
# micro_lip_press.py
# Treina/roda detector de micro "pressionar os labios" (AU24 proxy)
# - Baseado em LBF 68 pts (OpenCV)
# - Feature-chave: reducao relativa da altura da boca (LIP_UP-LIP_DN) sem grande aumento de largura
#
# Uso:
#  python scripts\testedetreino\micro_lip_press.py train --samples 200
#  python scripts\testedetreino\micro_lip_press.py run --display_width 1280

import argparse, time, urllib.request
from pathlib import Path
from collections import deque

import cv2, numpy as np

try:
    import joblib
    from sklearn.linear_model import LogisticRegression
except Exception:
    joblib = None
    LogisticRegression = None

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

# indices
EYE_L_OUT = 36
EYE_R_OUT = 45
MOUTH_L = 48; MOUTH_R = 54; LIP_UP = 51; LIP_DN = 57

def _dist(a,b): return float(np.hypot(a[0]-b[0], a[1]-b[1]))

def compute_frame_measures(lm):
    scale = _dist(lm[EYE_L_OUT], lm[EYE_R_OUT]) + 1e-6
    mouth_w = _dist(lm[MOUTH_L], lm[MOUTH_R]) / scale
    mouth_h = _dist(lm[LIP_UP], lm[LIP_DN]) / scale
    return dict(mouth_w=mouth_w, mouth_h=mouth_h)

class Feat:
    def __init__(self, height_drop, width_change, slope):
        self.v = np.array([height_drop, width_change, slope], np.float32)
    def as_vec(self): return self.v

def agg_window_feats(win, base):
    if not win: return None
    # AU24: altura diminui bastante; largura nao deve aumentar muito
    dh = [ (base['mouth_h']-f['mouth_h'])/max(0.01, base['mouth_h']) for f in win ]
    dw = [ (f['mouth_w']-base['mouth_w'])/max(0.01, base['mouth_w']) for f in win ]
    slope = (dh[-1]-dh[0]) / max(1, len(dh)-1)
    return Feat(float(np.max(dh)), float(np.max(np.abs(dw))), float(slope))

def draw_mouth(disp, lm):
    for idx in [MOUTH_L, MOUTH_R, LIP_UP, LIP_DN]:
        p = tuple(np.int32(lm[idx]))
        cv2.circle(disp, p, 2, (0,0,255), -1, cv2.LINE_AA)
    cv2.polylines(disp, [np.int32(lm[48:60])], True, (0,255,255), 1, cv2.LINE_AA)

def _put(d, s, p, c=(0,255,255)):
    cv2.putText(d, s, p, cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2, cv2.LINE_AA)

def cmd_train(args):
    if LogisticRegression is None: raise SystemExit("Instale scikit-learn e joblib.")
    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened(): raise SystemExit("Webcam nao encontrada.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))

    fm = facemark_lbf()
    base_buf = deque(maxlen=60)
    t0=time.time()
    print("Calibrando neutro (3s)...")
    while time.time()-t0 < 3.0:
        ok, frame = cap.read()
        if not ok: continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = detect_biggest_face(gray); disp = frame.copy()
        if face is not None:
            lm = landmarks_68(gray, face, fm)
            if lm is not None:
                draw_mouth(disp, lm)
                base_buf.append(compute_frame_measures(lm))
        _put(disp, "calibrando neutro...", (12,28))
        cv2.imshow("lip_press train", disp)
        if (cv2.waitKey(1)&0xFF) in (27, ord('q'), ord('Q')): break
    if not base_buf:
        cap.release(); cv2.destroyAllWindows(); raise SystemExit("Falha na calibracao.")
    baseline = {k: float(np.median([f[k] for f in base_buf])) for k in base_buf[0].keys()}

    pos, neg = [], []
    hist = deque(maxlen=args.win)
    print("Pressione levemente os labios (sem morder). S no APEX, N negativo.")
    while len(pos) < args.samples:
        ok, frame = cap.read()
        if not ok: continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = detect_biggest_face(gray); disp = frame.copy()
        if face is not None:
            lm = landmarks_68(gray, face, fm)
            if lm is not None:
                draw_mouth(disp, lm)
                hist.append(compute_frame_measures(lm))
        else:
            hist.clear()
        _put(disp, f"pos:{len(pos)}/{args.samples} neg:{len(neg)}", (12,28))
        _put(disp, "S apex | N negativo | Q sair", (12,52), (200,200,200))
        cv2.imshow("lip_press train", disp)
        k = cv2.waitKey(1)&0xFF
        if k in (27, ord('q'), ord('Q')): break
        if k in (ord('s'), ord('S')) and len(hist)>=max(5, args.win//2):
            f = agg_window_feats(list(hist), baseline)
            if f is not None: pos.append(f.as_vec())
        if k in (ord('n'), ord('N')) and len(hist)>=max(3, args.win//2):
            f = agg_window_feats(list(hist), baseline)
            if f is not None: neg.append(f.as_vec())
    cap.release(); cv2.destroyAllWindows()

    if pos and len(neg) < max(6, len(pos)//2):
        for _ in range(max(6, len(pos)//2) - len(neg)):
            neg.append(np.zeros_like(pos[0]))
    X = np.vstack(pos + neg).astype(np.float32)
    y = np.array([1]*len(pos) + [0]*len(neg), np.int32)
    clf = LogisticRegression(max_iter=500, class_weight="balanced")
    clf.fit(X,y)

    out = Path("models"); out.mkdir(parents=True, exist_ok=True)
    path = out/"micro_lip_press_lr.joblib"
    joblib.dump(dict(clf=clf, baseline=baseline, win=args.win, kind="lip_press"), path)
    print("Modelo salvo em:", path)

def cmd_run(args):
    if joblib is None: raise SystemExit("Instale joblib.")
    pack = joblib.load(args.model)
    clf = pack["clf"]; baseline = pack["baseline"]; winN = int(pack.get("win",9))

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened(): raise SystemExit("Webcam nao encontrada.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))

    fm = facemark_lbf()
    hist = deque(maxlen=winN)
    p_smooth = None

    while True:
        ok, frame = cap.read()
        if not ok: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        disp = frame.copy()
        face = detect_biggest_face(gray)
        p = 0.0
        if face is not None:
            lm = landmarks_68(gray, face, fm)
            if lm is not None:
                draw_mouth(disp, lm)
                hist.append(compute_frame_measures(lm))
                if len(hist)>=max(5, winN//2):
                    f = agg_window_feats(list(hist), baseline)
                    if f is not None:
                        p = float(clf.predict_proba(f.as_vec().reshape(1,-1))[0,1])
        p_smooth = p if p_smooth is None else 0.85*p_smooth + 0.15*p
        show = p_smooth

        _put(disp, f"prob_lip_press: {show:.2f}", (12,28))
        if show>0.6:
            cv2.rectangle(disp, (8,8), (disp.shape[1]-8, disp.shape[0]-8), (0,200,0), 2, cv2.LINE_AA)

        if args.display_width and disp.shape[1] != args.display_width:
            s = args.display_width/float(disp.shape[1])
            disp = cv2.resize(disp, (args.display_width, int(disp.shape[0]*s)), interpolation=cv2.INTER_NEAREST)
        cv2.putText(disp, "Q/ESC sair", (12,52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1, cv2.LINE_AA)
        cv2.imshow("lip_press run", disp)
        k = cv2.waitKey(1)&0xFF
        if k in (27, ord('q'), ord('Q')): break
    cap.release(); cv2.destroyAllWindows()

def main():
    ap = argparse.ArgumentParser(description="Micro lip press (train/run)")
    sub = ap.add_subparsers(dest="cmd")

    apT = sub.add_parser("train")
    apT.add_argument("--cam", type=int, default=0)
    apT.add_argument("--width", type=int, default=1280)
    apT.add_argument("--height", type=int, default=720)
    apT.add_argument("--fps", type=int, default=30)
    apT.add_argument("--win", type=int, default=9)
    apT.add_argument("--samples", type=int, default=200)
    apT.set_defaults(func=cmd_train)

    apR = sub.add_parser("run")
    apR.add_argument("--cam", type=int, default=0)
    apR.add_argument("--width", type=int, default=1280)
    apR.add_argument("--height", type=int, default=720)
    apR.add_argument("--fps", type=int, default=30)
    apR.add_argument("--display_width", type=int, default=1280)
    apR.add_argument("--model", type=str, default="models/micro_lip_press_lr.joblib")
    apR.set_defaults(func=cmd_run)

    args = ap.parse_args()
    if not args.cmd:
        ap.print_help(); return
    args.func(args)

if __name__ == "__main__":
    main()
