# realtime_blink_lbf_v2.py
# Piscadas com OpenCV Facemark LBF (68 pts) + EAR robusto
# Melhorias: limiar adaptativo + histerese + duracao em ms + periodo refratario
# + sincronia dos dois olhos + bridge de buracos
# python .\realtime_blink.py --display_width 1280 --fps 30 --min_ms 60 --max_ms 600 --refractory_ms 200 --bridge_frames 1
# Teclas:
#   Q/ESC sair | R zerar | M mirror | B beep | D debug on/off

import argparse, math, urllib.request, time
from pathlib import Path
from collections import deque
import cv2, numpy as np

# -------- download de modelos --------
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

# -------- detecao de face --------
def detect_face(gray):
    clf = cv2.CascadeClassifier(str(_haar_xml()))
    faces = clf.detectMultiScale(gray, 1.1, 5, minSize=(80,80))
    if len(faces)==0: return []
    faces = sorted(list(faces), key=lambda b:b[2]*b[3], reverse=True)
    return faces

# -------- EAR --------
EYE_R = [36, 37, 38, 39, 40, 41]  # olho direito (68 pts)
EYE_L = [42, 43, 44, 45, 46, 47]  # olho esquerdo

def _dist(a,b): return float(np.hypot(a[0]-b[0], a[1]-b[1]))

def ear_from6(pts):
    p1,p2,p3,p4,p5,p6 = pts
    num = _dist(p2,p6) + _dist(p3,p5)
    den = 2.0*_dist(p1,p4)
    return (num/den) if den>1e-6 else 0.0

def ear_from_landmarks(lm):
    le = ear_from6(lm[EYE_L]); re = ear_from6(lm[EYE_R])
    return 0.5*(le+re), le, re

# -------- HUD --------
def put_txt(img, s, org, col=(255,255,255), scale=0.7, th=2):
    x,y = org
    cv2.putText(img, s, (x+1,y+1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), th+2, cv2.LINE_AA)
    cv2.putText(img, s, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)

def bar(img, val, org=(12,90), w=240, h=12):
    x,y = org; v = max(0.0, min(1.0, val))
    cv2.rectangle(img, (x,y), (x+w, y+h), (60,60,60), 1, cv2.LINE_AA)
    cv2.rectangle(img, (x,y), (x+int(w*v), y+h), (80,200,80), -1, cv2.LINE_AA)

def _beep():
    try:
        import winsound; winsound.Beep(1400, 80)
    except Exception:
        pass

# -------- detector robusto com histerese --------
class BlinkFSM:
    """
    - Baseline adaptativa (media de olhos abertos) -> gera thr_close e thr_open (histerese).
    - Bridge de buracos: tolera picos de ate N frames acima do limiar durante o fechamento.
    - Duracao em ms (min/max) para aceitar piscada (captura piscadas rapidas ~100-150 ms).
    - Refractory: ignora novas contagens por N ms depois de contar 1 piscada.
    - Requer ambos olhos abaixo do limiar para fechar (sincronia dos olhos).
    """
    def __init__(self, fps, min_ms=60, max_ms=600, refractory_ms=200,
                 alpha_close=0.72, beta_open=0.85, bridge_frames=1,
                 thresh_fixed=0.0, min_face_w=100):
        self.fps = max(1, int(fps))
        self.min_f = max(1, int(self.fps*min_ms/1000.0))
        self.max_f = max(self.min_f+1, int(self.fps*max_ms/1000.0))
        self.refrac_f = max(1, int(self.fps*refractory_ms/1000.0))
        self.alpha = float(alpha_close)
        self.beta  = float(beta_open)
        self.bridge_frames = int(bridge_frames)
        self.thresh_fixed = float(thresh_fixed)
        self.min_face_w = int(min_face_w)

        self.count = 0
        self.state = "open"       # open | closing
        self.run = 0              # frames em fechamento
        self.bridge = 0           # frames acima do limiar dentro do fechamento
        self.last_end_f = -10**9  # fim da ultima piscada (frame idx)
        self.baseline_hist = deque(maxlen=150)  # EAR em aberto
        self.baseline = None
        self.frame_idx = 0
        self.debug = {}

    def _thresholds(self):
        if self.thresh_fixed > 0:
            thr_c = self.thresh_fixed
            thr_o = self.thresh_fixed + 0.04  # pequena histerese fixa
        else:
            base = self.baseline if self.baseline is not None else 0.3
            thr_c = max(0.12, min(0.35, base*self.alpha))
            thr_o = max(thr_c+0.02, min(0.45, base*self.beta))
        return thr_c, thr_o

    def update(self, ear, le, re, face_w):
        f = self.frame_idx; self.frame_idx += 1
        thr_c, thr_o = self._thresholds()

        # atualizar baseline quando claramente aberto
        if ear > thr_o and self.state == "open":
            self.baseline_hist.append(ear)
            if len(self.baseline_hist) >= 10:
                # mediana robusta
                self.baseline = float(np.median(self.baseline_hist))

        # checar qualidade minima da face (muito pequena = pular)
        quality_ok = face_w >= self.min_face_w and np.isfinite(ear)
        both_low = (le < thr_c) and (re < thr_c)

        # periodo refratario (impede duplo disparo)
        if f - self.last_end_f < self.refrac_f:
            self.state = "open"; self.run = 0; self.bridge = 0
            self.debug = dict(thr_c=thr_c, thr_o=thr_o, phase="refractory")
            return thr_c, thr_o, False

        blink_added = False
        if self.state == "open":
            if quality_ok and both_low:
                self.state = "closing"
                self.run = 1
                self.bridge = 0
            else:
                self.run = 0
            self.debug = dict(thr_c=thr_c, thr_o=thr_o, phase="open")

        elif self.state == "closing":
            if both_low:
                self.run += 1
            else:
                # tolera pequenos buracos durante fechamento
                if self.bridge < self.bridge_frames:
                    self.bridge += 1
                else:
                    # subiu (abriu) => finalizar evento
                    total = self.run
                    if self.min_f <= total <= self.max_f:
                        self.count += 1
                        blink_added = True
                        self.last_end_f = f
                    self.state = "open"
                    self.run = 0
                    self.bridge = 0
            self.debug = dict(thr_c=thr_c, thr_o=thr_o, phase="closing", run=self.run, bridge=self.bridge)

        return thr_c, thr_o, blink_added

# -------- principal --------
def main():
    ap = argparse.ArgumentParser(description="Piscadas robusto (LBF + EAR + histerese).")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--display_width", type=int, default=1280)
    # params de duracao (ms)
    ap.add_argument("--min_ms", type=int, default=60)
    ap.add_argument("--max_ms", type=int, default=600)
    ap.add_argument("--refractory_ms", type=int, default=200)
    ap.add_argument("--bridge_frames", type=int, default=1)
    # histerese / baseline
    ap.add_argument("--alpha_close", type=float, default=0.72)
    ap.add_argument("--beta_open", type=float, default=0.85)
    ap.add_argument("--thresh_fixed", type=float, default=0.0, help=">0 desativa adaptativo e usa valor fixo")
    ap.add_argument("--min_face_w", type=int, default=100)
    ap.add_argument("--no_mirror", action="store_true")
    ap.add_argument("--beep", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    if not hasattr(cv2, "face") or not hasattr(cv2.face, "createFacemarkLBF"):
        raise SystemExit("Instale opencv-contrib-python (cv2.face nao encontrado).")

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened(): raise SystemExit("Webcam nao encontrada.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))

    fps = cap.get(cv2.CAP_PROP_FPS) or float(args.fps)
    fsm = BlinkFSM(fps=fps, min_ms=args.min_ms, max_ms=args.max_ms,
                   refractory_ms=args.refractory_ms, bridge_frames=args.bridge_frames,
                   alpha_close=args.alpha_close, beta_open=args.beta_open,
                   thresh_fixed=args.thresh_fixed, min_face_w=args.min_face_w)

    mirror = not args.no_mirror
    dbg = args.debug

    fm = cv2.face.createFacemarkLBF()
    fm.loadModel(str(_lbf_yaml()))

    def draw_eyes(disp, lm):
        for idx in EYE_L+EYE_R:
            px,py = lm[idx]
            cv2.circle(disp, (int(px),int(py)), 1, (0,0,255), -1, cv2.LINE_AA)

    while True:
        ok, frame = cap.read()
        if not ok: break
        if mirror: frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        disp = frame.copy()

        faces = detect_face(gray)
        ear = le = re = None
        thr_c = thr_o = None

        if faces:
            x,y,w,h = faces[0]
            cv2.rectangle(disp, (x,y), (x+w,y+h), (0,255,255), 2, cv2.LINE_AA)
            rect = np.array([[x,y,w,h]])
            ok, landmarks = fm.fit(gray, rect)
            if ok and len(landmarks)>0:
                lm = landmarks[0].reshape(-1,2).astype(np.float32)
                draw_eyes(disp, lm.astype(int))
                ear, le, re = ear_from_landmarks(lm)
                thr_c, thr_o, added = fsm.update(ear, le, re, w)
                if added and args.beep: _beep()
                # borda vermelha enquanto abaixo do close
                if le is not None and re is not None and (le < thr_c and re < thr_c):
                    cv2.rectangle(disp, (8,8), (disp.shape[1]-8, disp.shape[0]-8), (0,0,255), 2, cv2.LINE_AA)
        else:
            # sem face: zera estado de fechamento
            fsm.state = "open"; fsm.run = 0; fsm.bridge = 0

        # HUD
        put_txt(disp, f"Blinks: {fsm.count}", (12,28), (0,255,255))
        if ear is not None:
            put_txt(disp, f"EAR:{ear:.3f} close:{(thr_c or 0):.3f} open:{(thr_o or 0):.3f}", (12,48), (200,200,255))
            bar(disp, max(0,min(1,(ear-0.10)/0.40)), org=(12,66), w=200, h=10)
        put_txt(disp, "Q/ESC sair | R zerar | M mirror | B beep | D debug", (12,88), (200,200,200), 0.6, 1)

        if dbg and fsm.debug:
            put_txt(disp, f"phase:{fsm.debug.get('phase')} run:{fsm.debug.get('run',0)} bridge:{fsm.debug.get('bridge',0)}", (12,110), (180,255,180), 0.6, 1)

        if args.display_width and disp.shape[1] != args.display_width:
            s = args.display_width / float(disp.shape[1])
            disp = cv2.resize(disp, (args.display_width, int(disp.shape[0]*s)), interpolation=cv2.INTER_NEAREST)

        cv2.imshow("Piscadas robusto (LBF + EAR + histerese)", disp)
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord('q'), ord('Q')): break
        elif k in (ord('r'), ord('R')):
            fsm.count = 0; fsm.last_end_f = -10**9
        elif k in (ord('m'), ord('M')):
            mirror = not mirror
        elif k in (ord('b'), ord('B')):
            args.beep = not args.beep
            if args.beep: _beep()
        elif k in (ord('d'), ord('D')):
            dbg = not dbg

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
