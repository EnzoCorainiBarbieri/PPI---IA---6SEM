# realtime_all_in_one.py
# tudo-em-um: treinar micro sorriso + realtime (ID + emocao + piscada + micromovimento)
# dependencias: opencv-contrib-python, numpy, scikit-learn, joblib, fer (deepface opcional)
# HUD em pt-BR sem acento.

import argparse, os, urllib.request, time, math
from pathlib import Path
from collections import deque

import cv2
import numpy as np

# ================= util: baixar assets =================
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

# ================= detecao de face =================
def detect_face(gray):
    clf = cv2.CascadeClassifier(str(_haar_xml()))
    faces = clf.detectMultiScale(gray, 1.1, 5, minSize=(80,80))
    if len(faces)==0: return None
    return max(faces, key=lambda b: b[2]*b[3])

# ================= landmarks LBF (68 pts) =================
def facemark_lbf():
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "createFacemarkLBF"):
        raise SystemExit("Instale opencv-contrib-python (cv2.face nao encontrado).")
    fm = cv2.face.createFacemarkLBF()
    fm.loadModel(str(_lbf_yaml()))
    return fm

def landmarks_68(gray, face_rect, fm):
    (x,y,w,h) = face_rect
    rect = np.array([[x,y,w,h]])
    ok, lms = fm.fit(gray, rect)
    if not ok or len(lms)==0: return None
    return lms[0].reshape(-1,2).astype(np.float32)

# ================= ID (LBPH) =================
def get_lbph():
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise SystemExit("Instale opencv-contrib-python (LBPH).")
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

# ================= emocao (preferir FER; deepface opcional) =================
_emoback = None
def top_emotion(face_bgr):
    global _emoback
    # tentar FER (nao precisa tensorflow)
    try:
        from fer import FER
        det = getattr(top_emotion, "_fer", None)
        if det is None:
            det = FER(mtcnn=False); top_emotion._fer = det
        top = det.top_emotion(face_bgr)
        if top and isinstance(top, tuple):
            _emoback = "fer"; return top[0], float(top[1])
    except Exception:
        pass
    # fallback deepface (exige tf; so se instalado)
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
        pass
    return "...", 0.0

# ================= piscada (EAR + histerese) =================
EYE_R = [36, 37, 38, 39, 40, 41]
EYE_L = [42, 43, 44, 45, 46, 47]

def _dist(a,b): return float(np.hypot(a[0]-b[0], a[1]-b[1]))
def ear_from6(pts):
    p1,p2,p3,p4,p5,p6 = pts
    num = _dist(p2,p6) + _dist(p3,p5)
    den = 2.0*_dist(p1,p4)
    return (num/den) if den>1e-6 else 0.0
def ear_from_landmarks(lm):
    le = ear_from6(lm[EYE_L]); re = ear_from6(lm[EYE_R])
    return 0.5*(le+re), le, re

class BlinkFSM:
    def __init__(self, fps, min_ms=60, max_ms=600, refractory_ms=200,
                 alpha_close=0.72, beta_open=0.85, bridge_frames=1,
                 thresh_fixed=0.0, min_face_w=100):
        self.fps = max(1,int(fps))
        self.min_f = max(1,int(self.fps*min_ms/1000.0))
        self.max_f = max(self.min_f+1,int(self.fps*max_ms/1000.0))
        self.refrac_f = max(1,int(self.fps*refractory_ms/1000.0))
        self.alpha=float(alpha_close); self.beta=float(beta_open)
        self.bridge_frames=int(bridge_frames); self.thresh_fixed=float(thresh_fixed)
        self.min_face_w=int(min_face_w)
        self.count=0; self.state="open"; self.run=0; self.bridge=0
        self.last_end_f=-10**9; self.baseline=None; self.base_hist=deque(maxlen=150)
        self.frame_idx=0; self.debug={}

    def _thresholds(self):
        if self.thresh_fixed>0:
            thr_c = self.thresh_fixed; thr_o = self.thresh_fixed+0.04
        else:
            base = self.baseline if self.baseline is not None else 0.3
            thr_c = max(0.12, min(0.35, base*self.alpha))
            thr_o = max(thr_c+0.02, min(0.45, base*self.beta))
        return thr_c, thr_o

    def update(self, ear, le, re, face_w):
        f=self.frame_idx; self.frame_idx+=1
        thr_c, thr_o = self._thresholds()
        if ear>thr_o and self.state=="open":
            self.base_hist.append(ear)
            if len(self.base_hist)>=10: self.baseline=float(np.median(self.base_hist))
        if f - self.last_end_f < self.refrac_f:
            self.state="open"; self.run=0; self.bridge=0; self.debug=dict(phase="refractory"); return thr_c,thr_o,False
        both_low = (le<thr_c) and (re<thr_c); blink_added=False
        if self.state=="open":
            if face_w>=self.min_face_w and both_low: self.state="closing"; self.run=1; self.bridge=0
            else: self.run=0
            self.debug=dict(phase="open")
        else:
            if both_low: self.run+=1
            else:
                if self.bridge<self.bridge_frames: self.bridge+=1
                else:
                    total=self.run
                    if self.min_f<=total<=self.max_f:
                        self.count+=1; blink_added=True; self.last_end_f=f
                    self.state="open"; self.run=0; self.bridge=0
            self.debug=dict(phase="closing", run=self.run, bridge=self.bridge)
        return thr_c,thr_o,blink_added

# ================= micro sorriso (train + features) =================
# indices iBUG 68:
EYE_L_OUT = 36
EYE_R_OUT = 45
MOUTH_L = 48; MOUTH_R = 54; LIP_UP = 51; LIP_DN = 57

def compute_frame_measures(lm):
    scale = _dist(lm[EYE_L_OUT], lm[EYE_R_OUT]) + 1e-6
    mouth_w = _dist(lm[MOUTH_L], lm[MOUTH_R]) / scale
    mouth_h = _dist(lm[LIP_UP], lm[LIP_DN]) / scale
    cx = 0.5*(lm[MOUTH_L,0]+lm[MOUTH_R,0]); cy = 0.5*(lm[LIP_UP,1]+lm[LIP_DN,1])
    raise_L = (cy - lm[MOUTH_L,1]) / scale
    raise_R = (cy - lm[MOUTH_R,1]) / scale
    retract_L = abs(lm[MOUTH_L,0]-cx) / scale
    retract_R = abs(lm[MOUTH_R,0]-cx) / scale
    return dict(mouth_w=mouth_w, mouth_h=mouth_h,
                raise_L=raise_L, raise_R=raise_R,
                retract_L=retract_L, retract_R=retract_R)

class Feat:
    def __init__(self, d_canto_mean, d_canto_max, d_w_ratio, d_h_ratio, slope):
        self.v = np.array([d_canto_mean, d_canto_max, d_w_ratio, d_h_ratio, slope], np.float32)
    def as_vec(self): return self.v

def agg_window_feats(win, base):
    if not win: return None
    d_raise = [0.5*((f['raise_L']-base['raise_L'])+(f['raise_R']-base['raise_R'])) for f in win]
    d_width = [(f['mouth_w']-base['mouth_w'])/max(0.05,base['mouth_w']) for f in win]
    d_height= [(f['mouth_h']-base['mouth_h'])/max(0.02,base['mouth_h']) for f in win]
    slope = (d_raise[-1]-d_raise[0]) / max(1,len(d_raise)-1)
    return Feat(float(np.mean(d_raise)), float(np.max(d_raise)),
                float(np.max(d_width)), float(np.max(d_height)), float(slope))

def draw_mouth(disp, lm):
    for idx in [MOUTH_L, MOUTH_R, LIP_UP, LIP_DN]:
        p = tuple(np.int32(lm[idx])); cv2.circle(disp, p, 2, (0,0,255), -1, cv2.LINE_AA)
    cv2.polylines(disp, [np.int32(lm[48:60])], True, (0,255,255), 1, cv2.LINE_AA)

# ================= UI helpers =================
def put_txt(img, s, org, col=(255,255,255), scale=0.7, th=2):
    x,y = org
    cv2.putText(img, s, (x+1,y+1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), th+2, cv2.LINE_AA)
    cv2.putText(img, s, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)

def bar(img, val, org=(12,88), w=240, h=12):
    x,y=org; v=max(0.0,min(1.0,val))
    cv2.rectangle(img,(x,y),(x+w,y+h),(60,60,60),1,cv2.LINE_AA)
    cv2.rectangle(img,(x,y),(x+int(w*v),y+h),(80,200,80),-1,cv2.LINE_AA)

def _beep():
    try:
        import winsound; winsound.Beep(1400,80)
    except Exception:
        pass

# ================= comandos =================
def cmd_train_smile(args):
    try:
        import joblib
        from sklearn.linear_model import LogisticRegression
    except Exception:
        raise SystemExit("Instale scikit-learn e joblib.")

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened(): raise SystemExit("Webcam nao encontrada.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))
    fm = facemark_lbf()

    # calibracao neutro 3s
    base_buf = deque(maxlen=60)
    t0=time.time()
    while time.time()-t0<3.0:
        ok, frame = cap.read()
        if not ok: continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = detect_face(gray)
        disp = frame.copy()
        if face is not None:
            lm = landmarks_68(gray, face, fm)
            if lm is not None:
                draw_mouth(disp, lm)
                base_buf.append(compute_frame_measures(lm))
        put_txt(disp,"calibrando neutro...",(12,28),(0,255,255))
        cv2.imshow("train micro sorriso", disp)
        if (cv2.waitKey(1)&0xFF) in (27, ord('q'), ord('Q')): cap.release(); cv2.destroyAllWindows(); return

    if not base_buf:
        cap.release(); cv2.destroyAllWindows()
        raise SystemExit("Falha na calibracao (sem face).")
    baseline = {k: float(np.median([f[k] for f in base_buf])) for k in base_buf[0].keys()}

    pos, neg = [], []
    hist = deque(maxlen=args.win)
    print("Aperte S no apice do micro sorriso, N para negativo, Q para sair.")
    while len(pos) < args.samples:
        ok, frame = cap.read()
        if not ok: continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = detect_face(gray)
        disp = frame.copy()
        if face is not None:
            lm = landmarks_68(gray, face, fm)
            if lm is not None:
                draw_mouth(disp, lm)
                hist.append(compute_frame_measures(lm))
        else:
            hist.clear()
        put_txt(disp, f"pos:{len(pos)}/{args.samples} neg:{len(neg)}", (12,28),(0,255,255))
        put_txt(disp, "S apice | N negativo | Q sair", (12,52),(200,200,200),0.6,1)
        cv2.imshow("train micro sorriso", disp)
        k = cv2.waitKey(1)&0xFF
        if k in (27, ord('q'), ord('Q')): break
        if k in (ord('s'), ord('S')):
            if len(hist)>=max(5,args.win//2):
                f = agg_window_feats(list(hist), baseline)
                if f is not None: pos.append(f.as_vec())
        if k in (ord('n'), ord('N')):
            if len(hist)>=max(3,args.win//2):
                f = agg_window_feats(list(hist), baseline)
                if f is not None: neg.append(f.as_vec())
    cap.release(); cv2.destroyAllWindows()

    # garantir negativos
    if pos and len(neg)<max(6,len(pos)//2):
        for _ in range(max(6,len(pos)//2)-len(neg)):
            neg.append(np.zeros_like(pos[0]))
    if not pos or not neg:
        raise SystemExit("Poucos exemplos. Refa ca o treino.")

    X = np.vstack(pos+neg).astype(np.float32)
    y = np.array([1]*len(pos) + [0]*len(neg), np.int32)

    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=500, class_weight="balanced")
    clf.fit(X,y)

    out_dir = Path("models"); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir/"micro_smile_lr.joblib"
    import joblib; joblib.dump(dict(clf=clf, baseline=baseline, win=args.win), path)
    print("Modelo salvo em:", path)

def cmd_run(args):
    # carregar modelos opcionais
    recog = names = None
    if args.id_model and Path(args.id_model).exists():
        try: recog, names = load_id_model(args.id_model)
        except Exception as e: print("[WARN] modelo ID:", e)

    smile = None
    if args.smile_model and Path(args.smile_model).exists():
        try:
            import joblib
            smile = joblib.load(args.smile_model)
        except Exception as e:
            print("[WARN] modelo micro sorriso:", e)

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened(): raise SystemExit("Webcam nao encontrada.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))
    fps = cap.get(cv2.CAP_PROP_FPS) or float(args.fps)

    fm = facemark_lbf()
    fsm = BlinkFSM(fps=fps, min_ms=args.min_ms, max_ms=args.max_ms,
                   refractory_ms=args.refractory_ms, bridge_frames=args.bridge_frames,
                   alpha_close=args.alpha_close, beta_open=args.beta_open,
                   thresh_fixed=args.blink_thresh, min_face_w=100)

    prev_gray=None; prev_lm=None
    micro_idx=0.0
    mode="pontos"
    prob_s=0.0; prob_s_smooth=None; smooth=True
    hist = deque(maxlen=smile["win"] if isinstance(smile, dict) and "win" in smile else 9)

    while True:
        ok, frame = cap.read()
        if not ok: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        disp = frame.copy()

        emo_lbl, emo_p = "...", 0.0       # evita UnboundLocalError
        name_txt = "desconhecido"
        ear = le = re = None
        thr_c = thr_o = None

        face = detect_face(gray)
        name_txt = "desconhecido"
        ear = le = re = None
        thr_c = thr_o = None

        if face is not None:
            x,y,w,h = face
            cv2.rectangle(disp,(x,y),(x+w,y+h),(0,255,255),2,cv2.LINE_AA)

            lm = landmarks_68(gray, face, fm)
            if lm is not None:
                # desenhar pontos basicos
                for p in lm.astype(int):
                    cv2.circle(disp, (p[0],p[1]), 1, (0,0,255), -1, cv2.LINE_AA)

                # ID (se houver)
                if recog is not None:
                    face_id = cv2.resize(gray[y:y+h, x:x+w], (160,160), interpolation=cv2.INTER_AREA)
                    pid, conf = recog.predict(face_id)
                    if conf < args.id_threshold and names and pid in names:
                        name_txt = f"{names[pid]} (conf={conf:.1f})"
                    else:
                        name_txt = f"desconhecido (conf={conf:.1f})"

                # emocao
                emo_lbl, emo_p = top_emotion(cv2.resize(frame[y:y+h,x:x+w], (224,224)))
                # piscada
                ear, le, re = ear_from_landmarks(lm)
                thr_c, thr_o, added = fsm.update(ear, le, re, w)
                if added and args.beep: _beep()

                # micromovimento (setas ou mapa)
                if prev_lm is not None and prev_lm.shape==lm.shape:
                    diff = lm - prev_lm
                    mag = np.linalg.norm(diff, axis=1)
                    if mode=="pontos":
                        for (p,d,m) in zip(lm.astype(int), diff, mag):
                            p0=(int(p[0]-d[0]), int(p[1]-d[1])); p1=(int(p[0]),int(p[1]))
                            col=(0,0,255) if m>0.8 else (60,200,60)
                            cv2.arrowedLine(disp,p0,p1,col,1,cv2.LINE_AA,tipLength=0.3)
                    else:
                        roi0 = prev_gray[y:y+h, x:x+w]; roi1 = gray[y:y+h, x:x+w]
                        if roi0.shape==roi1.shape and roi0.size>0:
                            flow = cv2.calcOpticalFlowFarneback(roi0, roi1, None, 0.5,3,21,3,5,1.2,0)
                            mag_d,_ = cv2.cartToPolar(flow[...,0], flow[...,1])
                            m_norm = np.clip(mag_d/3.0, 0, 1)
                            heat = cv2.applyColorMap((m_norm*255).astype(np.uint8), cv2.COLORMAP_JET)
                            disp[y:y+h, x:x+w] = cv2.addWeighted(disp[y:y+h, x:x+w], 0.6, heat, 0.4, 0)
                    mi = float(mag.mean()) if 'mag' in locals() and mag.size else 0.0
                    micro_idx = 0.9*micro_idx + 0.1*min(mi/3.0, 1.0)
                prev_lm = lm.copy()

                # micro sorriso (probabilidade)
                if isinstance(smile, dict) and "clf" in smile and "baseline" in smile:
                    hist.append(compute_frame_measures(lm))
                    if len(hist)>=max(5, (smile.get("win",9)//2)):
                        f = agg_window_feats(list(hist), smile["baseline"])
                        if f is not None:
                            from sklearn.linear_model import LogisticRegression  # apenas para type hints
                            clf = smile["clf"]
                            prob_s = float(clf.predict_proba(f.as_vec().reshape(1,-1))[0,1])
                else:
                    prob_s = 0.0
            else:
                prev_lm=None
        else:
            prev_lm=None
            micro_idx=0.95*micro_idx

        prev_gray = gray.copy()

        # smoothing de probabilidade de micro sorriso (visual mais estavel)
        if smooth:
            prob_s_smooth = prob_s if prob_s_smooth is None else (0.85*prob_s_smooth + 0.15*prob_s)
            pshow = prob_s_smooth
        else:
            pshow = prob_s

        # HUD
        put_txt(disp, f"ID: {name_txt}", (12,28), (0,255,255))
        put_txt(disp, f"Emocao: {emo_lbl} ({emo_p:.2f})", (12,48), (0,200,255))
        if ear is not None:
            put_txt(disp, f"EAR:{ear:.3f} close:{(thr_c or 0):.3f} open:{(thr_o or 0):.3f}  Blinks:{fsm.count}", (12,68))
        put_txt(disp, "Micro-indice: media do deslocamento de pontos (0-1)", (12,88))
        bar(disp, micro_idx, (12,106), 260, 10)
        put_txt(disp, f"prob_micro_sorriso: {pshow:.2f}", (12,130), (0,255,180))
        if pshow>0.6:
            cv2.rectangle(disp,(8,8),(disp.shape[1]-8,disp.shape[0]-8),(0,200,0),2,cv2.LINE_AA)

        put_txt(disp, "Teclas: Q sair | T pontos/mapa | B beep | D debug", (12,152), (200,200,200), 0.6, 1)

        if args.display_width and disp.shape[1] != args.display_width:
            s = args.display_width / float(disp.shape[1])
            disp = cv2.resize(disp, (args.display_width, int(disp.shape[0]*s)), interpolation=cv2.INTER_NEAREST)

        # borda quando olho abaixo de limiar (feedback de piscada)
        if ear is not None and thr_c is not None and (le<thr_c and re<thr_c):
            cv2.rectangle(disp,(6,6),(disp.shape[1]-6,disp.shape[0]-6),(0,0,255),2,cv2.LINE_AA)

        cv2.imshow("realtime all-in-one", disp)
        k = cv2.waitKey(1)&0xFF
        if k in (27, ord('q'), ord('Q')): break
        elif k in (ord('t'), ord('T')): mode = "mapa" if mode=="pontos" else "pontos"
        elif k in (ord('b'), ord('B')): args.beep = not args.beep
        elif k in (ord('d'), ord('D')): print("debug:", fsm.debug)

    cap.release(); cv2.destroyAllWindows()

# ================= CLI =================
def main():
    ap = argparse.ArgumentParser(description="All-in-one: micro sorriso + piscadas + realtime (ID/Emocao/Landmarks)")
    sub = ap.add_subparsers(dest="cmd")

    ap_tr = sub.add_parser("train_smile", help="treinar micro sorriso ao vivo")
    ap_tr.add_argument("--cam", type=int, default=0)
    ap_tr.add_argument("--width", type=int, default=1280)
    ap_tr.add_argument("--height", type=int, default=720)
    ap_tr.add_argument("--fps", type=int, default=30)
    ap_tr.add_argument("--samples", type=int, default=12)
    ap_tr.add_argument("--win", type=int, default=9, help="tamanho da janela curta")
    ap_tr.set_defaults(func=cmd_train_smile)

    ap_run = sub.add_parser("run", help="realtime com ID + emocao + piscada + micromovimento + micro sorriso")
    ap_run.add_argument("--cam", type=int, default=0)
    ap_run.add_argument("--width", type=int, default=1280)
    ap_run.add_argument("--height", type=int, default=720)
    ap_run.add_argument("--fps", type=int, default=30)
    ap_run.add_argument("--display_width", type=int, default=1280)
    ap_run.add_argument("--id_model", type=str, default="models/id_lbph.xml")
    ap_run.add_argument("--id_threshold", type=float, default=80.0)
    ap_run.add_argument("--smile_model", type=str, default="models/micro_smile_lr.joblib")
    # piscada params
    ap_run.add_argument("--min_ms", type=int, default=60)
    ap_run.add_argument("--max_ms", type=int, default=600)
    ap_run.add_argument("--refractory_ms", type=int, default=200)
    ap_run.add_argument("--bridge_frames", type=int, default=1)
    ap_run.add_argument("--alpha_close", type=float, default=0.72)
    ap_run.add_argument("--beta_open", type=float, default=0.85)
    ap_run.add_argument("--blink_thresh", type=float, default=0.0, help=">0 para fixo; 0 = adaptativo")
    ap_run.add_argument("--beep", action="store_true")
    ap_run.set_defaults(func=cmd_run)

    args = ap.parse_args()
    if not args.cmd:
        ap.print_help(); return
    args.func(args)

if __name__ == "__main__":
    main()
