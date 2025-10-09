# micro_smile.py
# treino e execucao de micro_sorriso com OpenCV LBF 68 pts (sem mediapipe)
# AU12 proxy (cantos da boca sobem/retraem) + medidas de largura/altura
# HUD/strings sem acento (pt-BR "sem acento")
#
# Comandos:
#   train: coleta exemplos ao vivo e treina um LogisticRegression
#   run  : carrega modelo e roda em tempo real
#
# Teclas (train):
#   S = marcar apice de micro sorriso (positivo)
#   N = adicionar exemplo negativo (neutro/nao-sorriso)
#   Q/ESC = sair
#
# Teclas (run):
#   T = toggle suavizacao
#   Q/ESC = sair

import argparse, os, urllib.request, time
from pathlib import Path
import cv2, numpy as np
from collections import deque
from dataclasses import dataclass

# opcional: sklearn so e necessario no treino e no run (para carregar)
try:
    import joblib
    from sklearn.linear_model import LogisticRegression
except Exception:
    joblib = None
    LogisticRegression = None

# ---------- download assets ----------
def _ensure(p: Path, url: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        urllib.request.urlretrieve(url, str(p))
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

# ---------- face detect ----------
def detect_face(gray):
    clf = cv2.CascadeClassifier(str(_haar_xml()))
    faces = clf.detectMultiScale(gray, 1.1, 5, minSize=(80,80))
    if len(faces)==0: return []
    faces = sorted(list(faces), key=lambda b:b[2]*b[3], reverse=True)
    return faces

# ---------- 68 pts indices (dlib/iBUG) ----------
# olhos externos para escala
EYE_L_OUT = 36
EYE_R_OUT = 45
# boca
MOUTH_L = 48
MOUTH_R = 54
LIP_UP = 51
LIP_DN = 57
NOSE_TIP = 33

def _dist(a,b): return float(np.hypot(a[0]-b[0], a[1]-b[1]))

@dataclass
class Feat:
    # features agregadas de uma janela curta
    d_canto_y_mean: float
    d_canto_y_max: float
    d_width_ratio: float
    d_height_ratio: float
    slope_y: float
    # vetor final
    def as_vec(self):
        return np.array([self.d_canto_y_mean, self.d_canto_y_max,
                         self.d_width_ratio, self.d_height_ratio,
                         self.slope_y], dtype=np.float32)

def landmarks_68(gray, face, fm):
    (x,y,w,h) = face
    rect = np.array([[x,y,w,h]])
    ok, lms = fm.fit(gray, rect)
    if not ok or len(lms)==0: return None
    lm = lms[0].reshape(-1,2).astype(np.float32)
    return lm

def compute_frame_measures(lm):
    # escala pela distancia interocular (externos 36-45)
    scale = _dist(lm[EYE_L_OUT], lm[EYE_R_OUT]) + 1e-6
    # bocao
    mouth_w = _dist(lm[MOUTH_L], lm[MOUTH_R]) / scale
    mouth_h = _dist(lm[LIP_UP], lm[LIP_DN]) / scale
    # centro da boca
    cx = 0.5*(lm[MOUTH_L,0]+lm[MOUTH_R,0])
    cy = 0.5*(lm[LIP_UP,1]+lm[LIP_DN,1])
    # levantada dos cantos (y decresce pra cima, entao invertemos sinal)
    raise_L = (cy - lm[MOUTH_L,1]) / scale
    raise_R = (cy - lm[MOUTH_R,1]) / scale
    # retracao lateral (canto afasta do centro)
    retract_L = (abs(lm[MOUTH_L,0]-cx) / scale)
    retract_R = (abs(lm[MOUTH_R,0]-cx) / scale)
    return dict(mouth_w=mouth_w, mouth_h=mouth_h,
                raise_L=raise_L, raise_R=raise_R,
                retract_L=retract_L, retract_R=retract_R)

def agg_window_feats(win, base):
    # win: lista de dicts de measures; base: baseline dict (neutro)
    if not win: return None
    d_raise = [0.5*((f['raise_L']-base['raise_L'])+(f['raise_R']-base['raise_R'])) for f in win]
    d_width = [(f['mouth_w']-base['mouth_w'])/max(0.05,base['mouth_w']) for f in win]
    d_height = [(f['mouth_h']-base['mouth_h'])/max(0.02,base['mouth_h']) for f in win]
    # slope simples (ultima - primeira)
    slope = (d_raise[-1]-d_raise[0]) / max(1,len(d_raise)-1)
    return Feat(
        d_canto_y_mean=float(np.mean(d_raise)),
        d_canto_y_max=float(np.max(d_raise)),
        d_width_ratio=float(np.max(d_width)),   # micro sorriso aumenta largura
        d_height_ratio=float(np.max(d_height)), # idealmente pouco aumento
        slope_y=float(slope)
    )

def draw_mouth(disp, lm):
    for idx in [MOUTH_L, MOUTH_R, LIP_UP, LIP_DN]:
        p = tuple(np.int32(lm[idx]))
        cv2.circle(disp, p, 2, (0,0,255), -1, cv2.LINE_AA)
    cv2.polylines(disp, [np.int32(lm[48:60])], True, (0,255,255), 1, cv2.LINE_AA)

# ---------- treino ao vivo ----------
def cmd_train(args):
    if LogisticRegression is None:
        raise SystemExit("Instale scikit-learn e joblib.")

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened(): raise SystemExit("Webcam nao encontrada.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))

    fm = cv2.face.createFacemarkLBF(); fm.loadModel(str(_lbf_yaml()))
    base_buf = deque(maxlen=60)  # ~2s @30fps
    pos_feats, neg_feats = [], []
    collecting = True
    start = time.time()

    print("Calibrando neutro 3s... fique neutro, sem mover a boca.")
    while time.time()-start < 3.0:
        ok, frame = cap.read()
        if not ok: continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_face(gray)
        disp = frame.copy()
        if faces:
            lm = landmarks_68(gray, faces[0], fm)
            if lm is not None:
                draw_mouth(disp, lm)
                base_buf.append(compute_frame_measures(lm))
        cv2.putText(disp, "calibrando neutro...", (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2, cv2.LINE_AA)
        cv2.imshow("micro_smile train", disp)
        if (cv2.waitKey(1)&0xFF) in (27, ord('q'), ord('Q')): break

    if not base_buf:
        cap.release(); cv2.destroyAllWindows()
        raise SystemExit("Falha na calibracao (sem face).")

    baseline = {k: float(np.median([f[k] for f in base_buf])) for k in base_buf[0].keys()}
    print("Baseline ok:", baseline)

    hist = deque(maxlen=args.win)  # janela curta para extrair feat
    samples_target = args.samples
    print("Agora faca micro sorrisos. Aperte S no apice. N para negativo.")

    while len(pos_feats) < samples_target:
        ok, frame = cap.read()
        if not ok: continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_face(gray)
        disp = frame.copy()

        lm = None
        if faces:
            lm = landmarks_68(gray, faces[0], fm)
            if lm is not None:
                draw_mouth(disp, lm)
                hist.append(compute_frame_measures(lm))
        else:
            hist.clear()

        cv2.putText(disp, f"pos:{len(pos_feats)}/{samples_target} neg:{len(neg_feats)}", (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2, cv2.LINE_AA)
        cv2.putText(disp, "S apice | N negativo | Q sair", (12,52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1, cv2.LINE_AA)
        cv2.imshow("micro_smile train", disp)
        k = cv2.waitKey(1)&0xFF
        if k in (27, ord('q'), ord('Q')): break
        elif k in (ord('n'), ord('N')):
            if len(hist)>=max(3, args.win//2):
                f = agg_window_feats(list(hist), baseline)
                if f is not None: neg_feats.append(f.as_vec())
        elif k in (ord('s'), ord('S')):
            if len(hist)>=max(5, args.win//2):
                f = agg_window_feats(list(hist), baseline)
                if f is not None: pos_feats.append(f.as_vec())

    cap.release(); cv2.destroyAllWindows()

    X = []
    y = []
    for v in pos_feats: X.append(v); y.append(1)
    # garanta alguns negativos
    if len(neg_feats) < max(6, len(pos_feats)//2):
        # sintetiza alguns negs da baseline
        for _ in range(max(6, len(pos_feats)//2) - len(neg_feats)):
            neg_feats.append(np.zeros_like(pos_feats[0]))
    for v in neg_feats: X.append(v); y.append(0)
    X = np.vstack(X).astype(np.float32); y = np.array(y, dtype=np.int32)

    if len(np.unique(y))<2:
        raise SystemExit("Poucos dados/labels. Refaça o treino.")

    clf = LogisticRegression(max_iter=500, class_weight="balanced")
    clf.fit(X, y)

    out_dir = Path("models"); out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "micro_smile_lr.joblib"
    joblib.dump(dict(clf=clf, baseline=baseline, win=args.win), model_path)
    print("Modelo salvo em:", model_path)

# ---------- execucao ----------
def cmd_run(args):
    if joblib is None:
        raise SystemExit("Instale joblib.")
    bundle = joblib.load(args.model)
    clf = bundle["clf"]; baseline = bundle["baseline"]; winN = int(bundle.get("win", 9))

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened(): raise SystemExit("Webcam nao encontrada.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))

    fm = cv2.face.createFacemarkLBF(); fm.loadModel(str(_lbf_yaml()))
    hist = deque(maxlen=winN)
    prob_smooth = None
    smoothing = True

    while True:
        ok, frame = cap.read()
        if not ok: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        disp = frame.copy()
        faces = detect_face(gray)

        p = 0.0
        if faces:
            lm = landmarks_68(gray, faces[0], fm)
            if lm is not None:
                draw_mouth(disp, lm)
                hist.append(compute_frame_measures(lm))
                if len(hist)>=max(5, winN//2):
                    f = agg_window_feats(list(hist), baseline)
                    if f is not None:
                        p = float(clf.predict_proba(f.as_vec().reshape(1,-1))[0,1])

        # smoothing exp.
        if smoothing:
            prob_smooth = p if prob_smooth is None else 0.85*prob_smooth + 0.15*p
            p_show = prob_smooth
        else:
            p_show = p

        cv2.putText(disp, f"prob_micro_sorriso: {p_show:.2f}", (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2, cv2.LINE_AA)
        if p_show>0.6:
            cv2.rectangle(disp, (8,8), (disp.shape[1]-8, disp.shape[0]-8), (0,200,0), 2, cv2.LINE_AA)

        if args.display_width and disp.shape[1] != args.display_width:
            s = args.display_width/float(disp.shape[1])
            disp = cv2.resize(disp, (args.display_width, int(disp.shape[0]*s)), interpolation=cv2.INTER_NEAREST)

        cv2.putText(disp, "Q/ESC sair | T smooth on/off", (12,52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1, cv2.LINE_AA)
        cv2.imshow("micro_smile run", disp)
        k = cv2.waitKey(1)&0xFF
        if k in (27, ord('q'), ord('Q')): break
        elif k in (ord('t'), ord('T')): smoothing = not smoothing

    cap.release(); cv2.destroyAllWindows()

# ---------- cli ----------
def main():
    ap = argparse.ArgumentParser(description="Micro sorriso por 68 pontos (LBF) + treino rapido")
    sub = ap.add_subparsers(dest="cmd")

    ap_train = sub.add_parser("train")
    ap_train.add_argument("--cam", type=int, default=0)
    ap_train.add_argument("--width", type=int, default=1280)
    ap_train.add_argument("--height", type=int, default=720)
    ap_train.add_argument("--fps", type=int, default=30)
    ap_train.add_argument("--samples", type=int, default=12, help="quantidade de positivos")
    ap_train.add_argument("--win", type=int, default=9, help="tamanho da janela de features")
    ap_train.set_defaults(func=cmd_train)

    ap_run = sub.add_parser("run")
    ap_run.add_argument("--cam", type=int, default=0)
    ap_run.add_argument("--width", type=int, default=1280)
    ap_run.add_argument("--height", type=int, default=720)
    ap_run.add_argument("--fps", type=int, default=30)
    ap_run.add_argument("--display_width", type=int, default=960)
    ap_run.add_argument("--model", type=str, required=True)
    ap_run.set_defaults(func=cmd_run)

    args = ap.parse_args()
    if not args.cmd:
        ap.print_help(); return
    args.func(args)

if __name__ == "__main__":
    main()
