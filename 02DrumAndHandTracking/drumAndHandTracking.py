# virtual_drum2.py — vektörel (ışıklı) pad'li sanal bateri
import threading
import time
import wave
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import simpleaudio as sa


# ---------- Ses yardımcıları ----------
def load_wav_mono(path: Path):
    wf = wave.open(str(path), 'rb')
    n_channels = wf.getnchannels()
    sampwidth = wf.getsampwidth()
    framerate = wf.getframerate()
    n_frames = wf.getnframes()
    data = wf.readframes(n_frames)
    dtype = {1: np.int8, 2: np.int16}.get(sampwidth)
    if dtype is None:
        raise ValueError("Unsupported sample width")
    arr = np.frombuffer(data, dtype=dtype)
    if n_channels > 1:
        arr = arr.reshape(-1, n_channels)
        arr = arr.mean(axis=1).astype(dtype)
    return framerate, arr

def play_wav_scaled(sr, samples, volume=1.0):
    scaled = (samples.astype(np.float32) * float(np.clip(volume, 0.0, 1.0))).astype(np.int16)
    sa.play_buffer(scaled.tobytes(), 1, 2, sr)

# --- Basit synth: yoksa varsayılan sesleri üret ---
def write_wav_mono(path: Path, sr: int, data: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    data16 = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sr)
        wf.writeframes(data16.tobytes())

def make_kick(sr=44100, dur=0.22):
    t = np.linspace(0, dur, int(sr*dur), False)
    f0, f1 = 130, 45
    f = np.linspace(f0, f1, t.size)
    env = np.exp(-t*14)
    sig = np.sin(2*np.pi*np.cumsum(f)/sr) * env
    click = (np.random.randn(t.size) * np.exp(-t*120) * 0.2)
    return (sig*0.85 + click*0.2)

def make_snare(sr=44100, dur=0.16):
    t = np.linspace(0, dur, int(sr*dur), False)
    noise = np.random.randn(t.size)
    env = np.exp(-t*35)
    body = np.sin(2*np.pi*180*t) * np.exp(-t*20) * 0.25
    return (noise*env*0.7 + body)*0.9

def make_hihat(sr=44100, dur=0.09):
    t = np.linspace(0, dur, int(sr*dur), False)
    noise = np.random.randn(t.size)
    env = np.exp(-t*70)
    hp = noise - np.convolve(noise, np.ones(9)/9, mode='same')  # kaba high-pass
    return (hp * env) * 0.6

def make_tom(sr=44100, dur=0.18, freq=150):
    t = np.linspace(0, dur, int(sr*dur), False)
    env = np.exp(-t*18)
    sig = np.sin(2*np.pi*freq*t) * env
    return sig * 0.85

def ensure_default_sounds(sounds_dir: Path):
    sr = 44100
    files = {
        "kick.wav":  make_kick(sr),
        "snare.wav": make_snare(sr),
        "hihat.wav": make_hihat(sr),
        "tom.wav":   make_tom(sr, freq=170),
        "crash.wav": make_hihat(sr, dur=0.35) * 0.9,  # uzun hi-hat tadında crash
    }
    created = []
    for name, sig in files.items():
        p = sounds_dir / name
        if not p.exists():
            write_wav_mono(p, sr, sig)
            created.append(name)
    if created:
        print("Varsayılan sesler oluşturuldu:", ", ".join(created))

# ---------- Vektörel pad sınıfı ----------
class DrumPad:
    def __init__(self, name, center, radius, wav_path, color=(180,140,80), cooldown=0.14):
        if not isinstance(wav_path, (str, Path)):
            raise TypeError(f"wav_path must be str or Path, got {type(wav_path)}")
        self.name = name
        self.cx, self.cy = center
        self.r = radius
        self.wav_path = Path(wav_path)
        self.color = color
        self.cooldown = cooldown
        self.last_hit = 0.0
        self.sr, self.samples = load_wav_mono(self.wav_path)
        self.flash_until = 0.0
        self.pulse_end = 0.0  # vurunca minicik büyüsün

    def contains(self, x, y):
        return (x - self.cx)**2 + (y - self.cy)**2 <= self.r**2

    def try_hit(self, velocity):
        now = time.time()
        if now - self.last_hit < self.cooldown:
            return False
        vol = np.clip((velocity - 220) / 900, 0.06, 1.0)  # hız->ses eşlemesi
        threading.Thread(target=play_wav_scaled, args=(self.sr, self.samples, vol), daemon=True).start()
        self.last_hit = now
        self.flash_until = now + 0.12
        self.pulse_end = now + 0.08
        return True

    def draw(self, img):
        # gölge
        shadow_r = int(self.r * 1.08)
        overlay = img.copy()
        cv2.circle(overlay, (self.cx, self.cy+6), shadow_r, (0,0,0), -1)
        img[:] = cv2.addWeighted(overlay, 0.15, img, 0.85, 0)

        # vurma anında minik büyü
        scale = 1.06 if time.time() < self.pulse_end else 1.0
        r_draw = int(self.r * scale)

        # dış halka
        cv2.circle(img, (self.cx, self.cy), r_draw, (40,40,40), 6)

        # iç yüzey (hafif gradient taklidi)
        grad = img.copy()
        cv2.circle(grad, (self.cx, self.cy), r_draw-6, self.color, -1)
        img[:] = cv2.addWeighted(grad, 0.75, img, 0.25, 0)

        # vurunca yeşil glow
        if time.time() < self.flash_until:
            glow = img.copy()
            cv2.circle(glow, (self.cx, self.cy), int(r_draw*1.05), (0,255,0), -1)
            img[:] = cv2.addWeighted(glow, 0.20, img, 0.80, 0)

        # isim
        cv2.putText(img, self.name, (self.cx - self.r + 8, self.cy - self.r + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245,245,245), 2)

# ---------- MediaPipe el takipçisi ----------
class HandDetector:
    def __init__(self, maxHands=2, detectionCon=0.65, trackCon=0.65, modelComplexity=1):
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=False,
            max_num_hands=maxHands,
            model_complexity=modelComplexity,
            min_detection_confidence=detectionCon,
            min_tracking_confidence=trackCon
        )
        self.mpDraw = mp.solutions.drawing_utils
        self.results = None

    def process(self, image):
        imgRGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)
        return self.results

    def draw(self, image):
        if self.results and self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                self.mpDraw.draw_landmarks(image, handLms, self.mpHands.HAND_CONNECTIONS)

# ---------- Ana uygulama ----------
def main():
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    screen_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    screen_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    base_dir = Path(__file__).resolve().parent
    sounds_dir = base_dir / "sounds"
    ensure_default_sounds(sounds_dir)  # yoksa otomatik üretir

    # Pad yerleşimi (dairesel, davul düzenine benzer)
        # Pad yerleşimi (biraz daha uzak)
        # Pad yerleşimi (daha geniş sahne düzeni)
        # Pad yerleşimi (geniş sahne + konum ayarı)
    cx = screen_w // 2
    bottom = screen_h - 60            # tüm seti biraz aşağı taşıdık
    unit = int(min(screen_w, screen_h) * 0.14)  # geniş aralık

    pads = [
        # Kick: biraz sola ve aşağıya
        DrumPad("Kick",  (cx - int(unit*0.4),     bottom - int(unit*0.8)), int(unit*1.3),
                sounds_dir/"kick.wav",  color=(80,120,220)),

        # Snare: sol altta
        DrumPad("Snare", (cx - int(unit*3.0),     bottom - int(unit*2.5)), int(unit*1.0),
                sounds_dir/"snare.wav", color=(200,200,200)),

        # Tom1: biraz sağ-aşağı
        DrumPad("Tom1",  (cx + int(unit*0.2),     bottom - int(unit*3.1)), int(unit*1.0),
                sounds_dir/"tom.wav",   color=(180,140,80)),

        # Tom2: daha sağ-aşağı
        DrumPad("Tom2",  (cx + int(unit*1.8),     bottom - int(unit*2.9)), int(unit*1.0),
                sounds_dir/"tom.wav",   color=(170,130,75)),

        # HiHat: solda, biraz yüksek
        DrumPad("HiHat", (cx - int(unit*4.2),     bottom - int(unit*3.4)), int(unit*1.0),
                sounds_dir/"hihat.wav", color=(220,220,60)),

        # Crash: sağ üstte
        DrumPad("Crash", (cx + int(unit*4.3),     bottom - int(unit*3.7)), int(unit*1.1),
                sounds_dir/"crash.wav", color=(230,200,80)),
    ]




    detector = HandDetector(maxHands=2, detectionCon=0.65, trackCon=0.65)

    # parmak ucu (id=8) pozisyon & hız takibi
    prev = {}  # el_index -> (x, y, t)
    fps_t = time.time()

    while True:
        ok, img = cap.read()
        if not ok or img is None:
            print("Kamera frame alınamadı.")
            break

        img = cv2.flip(img, 1)
        detector.process(img)
        detector.draw(img)

        # Pad'leri çiz
        for pad in pads:
            pad.draw(img)

        # El tespiti ve vuruş algısı
        if detector.results and detector.results.multi_hand_landmarks:
            for h_idx, handLms in enumerate(detector.results.multi_hand_landmarks):
                h, w = img.shape[:2]
                tip = handLms.landmark[8]  # işaret parmağı ucu
                x, y = int(tip.x * w), int(tip.y * h)
                cv2.circle(img, (x, y), 7, (0,255,0), cv2.FILLED)

                now = time.time()
                if h_idx in prev:
                    px, py, pt = prev[h_idx]
                    dt = max(now - pt, 1e-6)
                    dy = (y - py)  # aşağı doğru + (ayna modunda)
                    speed = abs(dy) / dt  # px/s
                else:
                    speed = 0.0

                for pad in pads:
                    if pad.contains(x, y):
                        if speed > 220.0 and (y - prev.get(h_idx, (x, y, now))[1]) > 0:
                            pad.try_hit(speed)

                prev[h_idx] = (x, y, now)

        # FPS
        ct = time.time()
        fps = 1.0 / max(ct - fps_t, 1e-6)
        fps_t = ct
        cv2.putText(img, f'FPS: {int(fps)}', (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        cv2.imshow("Virtual Drum (Vector Pads)", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
