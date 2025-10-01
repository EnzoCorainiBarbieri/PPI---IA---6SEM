# record_microexp_dataset.py (v3) - grava videos + landmarks (mesh ou lbf) + micro-indice
#micro-expressoes, os videos sao anotados por tres fases temporais:
#onset (inicio): momento em que a musculatura facial comeca a se contrair; a mudanca ainda e fraca e esta crescendo. 
#Frontiers
#+1
#apice (pico): quadro em que a expressao atinge a maior intensidade (o “ponto alto”). Muitos trabalhos usam o quadro apice como referencia para treinar/avaliar. 
#ScienceDirect
#+1

# record_microexp_dataset.py (v4) - PT-BR sem acento
# Gravador de micro-expressoes com:
# - ROI por mouse (clique e arraste) e limpar com botao direito
# - Landmarks (Mesh 468/478 se mediapipe; fallback LBF 68)
# - Micro-indice + timeline + heatmap (optical flow Farneback)
# - Marcacao rapida (Espaco: onset->apice->offset) e teclas I/A/F
# - Indicador automatico (S) com beep quando micro-indice ultrapassa limiar
#
# Atalhos:
#   R = iniciar/parar gravacao
#   Espaco = ciclo onset/apice/offset
#   i/a/f = onset/apice/offset manual
#   0..6/M = rotulo do clipe (0 neutral,1 angry,2 disgust,3 fear,4 happy,5 sad,6 surprise, M micro)
#   S = alterna indicador automatico (heatmap+beep)
#   C = alterna salvar quadro inteiro / so face
#   H = ajuda (toggle)
#   Q/ESC = sair

import csv, time, urllib.request, math
from pathlib import Path
import argparse, os, sys
import cv2
import numpy as np

# ---------- utils de download ----------
def _ensure(p: Path, url: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        urllib.request.urlretrieve(url, str(p))
    return p

def _haar_xml() -> Path:
    return _ensure(Path("src/data/cascades/haarcascade_frontalface_default.xml"),
        "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml")

def _lbf_yaml() -> Path:
    return _ensure(Path("src/data/facemark/lbfmodel.yaml"),
        "https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml")

# ---------- detecao de face ----------
def detect_face(gray):
    clf = cv2.CascadeClassifier(str(_haar_xml()))
    faces = clf.detectMultiScale(gray, 1.1, 5, minSize=(80,80))
    if len(faces)==0: return None
    return max(faces, key=lambda b:b[2]*b[3])

# ---------- landmarks: Face Mesh (preferencia) / LBF (fallback) ----------
class LandmarkDetector:
    def __init__(self):
        self.mode=None; self.mesh=None; self.fm=None; self.mp=None
        try:
            import mediapipe as mp
            self.mp = mp
            self.mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1,
                refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5
            )
            self.mode="mesh"
        except Exception:
            self.mode=None
        if self.mode is None:
            if not hasattr(cv2, "face") or not hasattr(cv2.face, "createFacemarkLBF"):
                self.mode="none"
            else:
                self.fm=cv2.face.createFacemarkLBF()
                self.fm.loadModel(str(_lbf_yaml()))
                self.mode="lbf"

    def run(self, frame_bgr, gray, bbox):
        if self.mode=="mesh":
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self.mesh.process(rgb)
            if not res.multi_face_landmarks: return None
            h,w = gray.shape[:2]
            lm = res.multi_face_landmarks[0].landmark
            pts = np.array([[int(p.x*w), int(p.y*h)] for p in lm], dtype=np.int32)
            return pts
        elif self.mode=="lbf":
            x,y,w,h = bbox
            rect = np.array([[x,y,w,h]])
            ok, landmarks = self.fm.fit(gray, rect)
            if ok and len(landmarks)>0:
                return landmarks[0].reshape(-1,2).astype(np.int32)
        return None

# ---------- HUD ----------
def put_txt(img, s, org, col=(255,255,255), scale=0.7, th=2):
    x,y = org
    cv2.putText(img, s, (x+1,y+1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), th+2, cv2.LINE_AA)
    cv2.putText(img, s, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)

def draw_bar(img, val, org=(12,90), w=320, h=16):
    x,y = org
    cv2.rectangle(img, (x,y), (x+w,y+h), (60,60,60), 1, cv2.LINE_AA)
    cv2.rectangle(img, (x,y), (x+int(w*max(0,min(1,val))), y+h), (40,180,60), -1, cv2.LINE_AA)

# ---------- mouse ROI ----------
class RoiSelector:
    def __init__(self):
        self.drag=False; self.x0=self.y0=0; self.roi=None
    def on_mouse(self, ev, x, y, flags, _param):
        if ev==cv2.EVENT_LBUTTONDOWN:
            self.drag=True; self.x0=x; self.y0=y; self.roi=None
        elif ev==cv2.EVENT_MOUSEMOVE and self.drag:
            x1,y1 = min(self.x0,x), min(self.y0,y)
            w,h = abs(x-self.x0), abs(y-self.y0)
            self.roi=(x1,y1,w,h)
        elif ev==cv2.EVENT_LBUTTONUP:
            self.drag=False
        elif ev==cv2.EVENT_RBUTTONDOWN:
            self.roi=None

# ---------- beep opcional ----------
def _beep():
    try:
        import winsound
        winsound.Beep(1400, 80)
    except Exception:
        pass

# ---------- main ----------
LABELS = {ord('0'):'neutral', ord('1'):'angry', ord('2'):'disgust', ord('3'):'fear',
          ord('4'):'happy',  ord('5'):'sad',   ord('6'):'surprise', ord('m'):'micro'}

def main():
    ap = argparse.ArgumentParser(description="Gravador micro-expressoes com ROI e indicador.")
    ap.add_argument("--out_dir", type=str, default="src/data/microexp")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--face_only", action="store_true")
    ap.add_argument("--heat_thresh", type=float, default=0.18, help="limiar do micro-indice para beep/heatmap")
    args = ap.parse_args()

    root = Path(args.out_dir); vids = root/"videos"; vids.mkdir(parents=True, exist_ok=True)
    manifest = root/"manifest.csv"
    if not manifest.exists():
        with open(manifest, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["video","timestamp","fps","width","height","label",
                                    "onset","apex","offset","face_only","roi_x","roi_y","roi_w","roi_h"])

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened(): raise SystemExit("Webcam nao encontrada.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))

    lmd = LandmarkDetector()
    roi = RoiSelector()

    cv2.namedWindow("Gravador Micro-Expressoes (R grava; H ajuda)")
    cv2.setMouseCallback("Gravador Micro-Expressoes (R grava; H ajuda)", roi.on_mouse)

    rec=False; writer=None; clip=None
    face_only=args.face_only
    onset=apex=offset=None
    rotulo="micro"
    fourcc=cv2.VideoWriter_fourcc(*"mp4v")
    prev_gray=None
    micro_idx=0.0
    auto_on=True
    show_help=True

    # timeline (largura 200px)
    tl_w, tl_h = 200, 28
    timeline = np.zeros((tl_h, tl_w, 3), np.uint8)

    while True:
        ok, frame = cap.read()
        if not ok: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        disp = frame.copy()

        # face
        bbox = detect_face(gray)
        if bbox is not None:
            x,y,w,h = bbox
            cv2.rectangle(disp, (x,y), (x+w,y+h), (0,255,255), 2, cv2.LINE_AA)

        # landmarks (apenas para visual)
        if bbox is not None:
            lm = lmd.run(frame, gray, bbox)
            if lm is not None and lmd.mode=="lbf":
                for (px,py) in lm.astype(int):
                    cv2.circle(disp, (px,py), 1, (0,0,255), -1, cv2.LINE_AA)

        # ROI por mouse
        if roi.roi is not None:
            rx,ry,rw,rh = roi.roi
            rx = max(0, min(rx, disp.shape[1]-1)); ry = max(0, min(ry, disp.shape[0]-1))
            rw = max(1, min(rw, disp.shape[1]-rx)); rh = max(1, min(rh, disp.shape[0]-ry))
            cv2.rectangle(disp, (rx,ry), (rx+rw,ry+rh), (0,200,0), 2, cv2.LINE_AA)

        # area analisada = ROI se existir, senao bbox, senao quadro todo
        if roi.roi is not None: area = roi.roi
        elif bbox is not None:  area = bbox
        else:                   area = (0,0,disp.shape[1], disp.shape[0])
        ax,ay,aw,ah = area

        # micro-indice via Farneback no ROI
        if prev_gray is not None and aw>4 and ah>4:
            roi0 = prev_gray[ay:ay+ah, ax:ax+aw]
            roi1 = gray[ay:ay+ah, ax:ax+aw]
            if roi0.shape == roi1.shape and roi0.size>0:
                flow = cv2.calcOpticalFlowFarneback(roi0, roi1, None, 0.5, 3, 21, 3, 5, 1.2, 0)
                mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
                m_norm = np.clip(mag/3.0, 0, 1)
                mi = float(np.mean(m_norm))
                micro_idx = 0.9*micro_idx + 0.1*mi

                # timeline: empurra 1 coluna para a direita e desenha nova barra
                timeline[:,1:,:] = timeline[:,:-1,:]
                timeline[:,:, :] = np.clip(timeline[:,:, :], 0, 255)
                timeline[:,0,:] = 0
                hbar = int((tl_h-2) * micro_idx)
                cv2.rectangle(timeline, (0, tl_h-2-hbar), (3, tl_h-2), (40,180,60), -1)

                # heatmap opcional
                if auto_on:
                    heat = cv2.applyColorMap((m_norm*255).astype(np.uint8), cv2.COLORMAP_JET)
                    disp[ay:ay+ah, ax:ax+aw] = cv2.addWeighted(disp[ay:ay+ah, ax:ax+aw], 0.7, heat, 0.3, 0)
                    if micro_idx >= args.heat_thresh:
                        cv2.rectangle(disp, (ax,ay), (ax+aw,ay+ah), (0,0,255), 2, cv2.LINE_AA)
                        _beep()

        prev_gray = gray.copy()

        # HUD
        put_txt(disp, f"R: {'ON' if rec else 'OFF'} | Rotulo: {rotulo} | ROI: mouse arrasta (botao dir limpa)", (12,28), (0,255,255))
        put_txt(disp, "Espaco=onset/apice/offset | I/A/F=manual | S=indicador auto | C=crop face | H=ajuda | Q=SAIR", (12,48), (200,200,200), 0.6, 1)
        put_txt(disp, "Micro-indice (0-1): media do movimento na area selecionada", (12,70))
        draw_bar(disp, micro_idx, org=(12,90), w=320, h=16)

        # timeline e mini legenda
        tl_pad = disp.copy()
        th, tw = timeline.shape[:2]
        x0 = 12; y0 = 112
        tl_view = cv2.resize(timeline, (tw, th), interpolation=cv2.INTER_NEAREST)
        tl_view = cv2.copyMakeBorder(tl_view, 1,1,1,1, cv2.BORDER_CONSTANT, value=(50,50,50))
        H, W = disp.shape[:2]
        y1 = min(y0+th+2, H-1); x1 = min(x0+tw+2, W-1)
        disp[y0:y1, x0:x1] = tl_view[:y1-y0, :x1-x0]
        put_txt(disp, "timeline (esq=agora)", (x0+4, y0-6), (180,180,180), 0.5, 1)

        # ajuda
        if show_help:
            lines = [
                "Controles:",
                " - Mouse: desenha ROI (foco da micro-expresao). Botao direito limpa.",
                " - R: gravar/pausar. C: salvar so face ou quadro inteiro.",
                " - Espaco: ciclo rapido onset -> apice -> offset.",
                " - I/A/F: marcar onset/apice/offset manualmente.",
                " - S: indicador automatico (heatmap + beep) baseado em optical flow.",
                " - 0..6/M: rotulo do clipe. Q/ESC: sair."
            ]
            y = 140
            for ln in lines:
                put_txt(disp, ln, (12,y), (255,255,120), 0.55, 1); y += 18

        # gravacao
        if rec:
            out_frame = frame if not (face_only and bbox is not None) else frame[y:y+h, x:x+w]
            if writer is None:
                H,W = out_frame.shape[:2]
                writer = cv2.VideoWriter(str(vids/clip), fourcc, float(args.fps), (W,H))
            writer.write(out_frame)

        # exibir
        cv2.imshow("Gravador Micro-Expressoes (R grava; H ajuda)", disp)
        k = cv2.waitKey(1) & 0xFF

        # teclas
        if k in LABELS: rotulo = LABELS[k]
        elif k in (ord('c'),ord('C')): face_only = not face_only
        elif k in (ord('s'),ord('S')): auto_on = not auto_on
        elif k in (ord('h'),ord('H')): show_help = not show_help
        elif k in (ord('r'),ord('R')):
            if not rec:
                ts = time.strftime("%Y%m%d-%H%M%S")
                clip = f"{ts}_{rotulo}.mp4"; writer=None; rec=True
                onset = apex = offset = None
            else:
                rec=False
                if writer is not None: writer.release(); writer=None
                vpath = vids/clip
                # salva uma linha no manifest
                if vpath.exists():
                    rx,ry,rw,rh = (roi.roi if roi.roi is not None else (0,0,0,0))
                    with open(manifest, "a", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow([str(vpath), time.strftime("%Y-%m-%d %H:%M:%S"),
                                                args.fps, args.width, args.height, rotulo,
                                                onset if onset is not None else "",
                                                apex if apex is not None else "",
                                                offset if offset is not None else "",
                                                int(face_only),
                                                rx,ry,rw,rh])
        elif k in (ord('i'),ord('I')): onset = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        elif k in (ord('a'),ord('A')): apex  = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        elif k in (ord('f'),ord('F')): offset= int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        elif k == 32:  # Espaco: ciclo rapido onset->apice->offset
            cur = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if onset is None: onset = cur
            elif apex is None: apex = cur
            elif offset is None: offset = cur
            else: onset=apex=offset=None  # reinicia ciclo
        elif k in (27, ord('q'), ord('Q')): break

    if writer is not None: writer.release()
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
