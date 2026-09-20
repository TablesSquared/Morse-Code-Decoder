import sys, time
from collections import Counter
import numpy as np
from PySide6.QtCore import Qt, QRect, QPointF, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QImage, QPainter, QPen, QPolygonF
from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices
from PySide6.QtWidgets import (QApplication, QComboBox, QHBoxLayout, QLabel, QPushButton, QSpinBox, QTabWidget,
                               QVBoxLayout, QWidget)

_T = ("A .-,B -...,C -.-.,D -..,E .,F ..-.,G --.,H ....,I ..,J .---,K -.-,L .-..,M --,N -.,O ---,P .--.,"
      "Q --.-,R .-.,S ...,T -,U ..-,V ...-,W .--,X -..-,Y -.--,Z --..,0 -----,1 .----,2 ..---,3 ...--,"
      "4 ....-,5 .....,6 -....,7 --...,8 ---..,9 ----.")
REV = {c: l for l, c in (x.split() for x in _T.split(","))}


def decode(toks):
    return "".join(" " if t == "/" else " | " if t == "|" else REV.get(t, "?") for t in toks)


def cluster2(x):
    lo, hi = min(x), max(x)
    for _ in range(20):
        a = [v for v in x if abs(v - lo) <= abs(v - hi)]
        b = [v for v in x if abs(v - lo) > abs(v - hi)]
        if not a or not b:
            break
        lo, hi = float(np.mean(a)), float(np.mean(b))
    return lo, hi


def find_period(t, tol=0.85):
    n = len(t)
    for p in range(1, n // 2 + 1):
        if sum(t[i] == t[i + p] for i in range(n - p)) / (n - p) >= tol:
            return p


def analyze(samples, loop_units=12, min_run=0.025, min_contrast=12, dash_ms=0, letter_ms=0, word_ms=0):
    if len(samples) < 20:
        return None
    t = np.array([s[0] for s in samples])
    v = np.array([s[1] for s in samples])
    lo_v, hi_v = np.percentile(v, [2, 98])
    if hi_v - lo_v < min_contrast:
        return None
    lo_t = lo_v + 0.4 * (hi_v - lo_v)
    hi_t = lo_v + 0.6 * (hi_v - lo_v)
    state = v[0] > (lo_v + hi_v) / 2
    start, raw = t[0], []
    for ti, vi in zip(t, v):
        new = state
        if state and vi < lo_t:
            new = False
        elif not state and vi > hi_t:
            new = True
        if new != state:
            raw.append([state, ti - start])
            state, start = new, ti
    runs = raw[1:]
    changed = True
    while changed:
        changed = False
        for i in range(1, len(runs) - 1):
            if runs[i][1] < min_run:
                runs[i - 1][1] += runs[i][1] + runs[i + 1][1]
                del runs[i:i + 2]
                changed = True
                break
    on = [d for s, d in runs if s]
    if len(on) < 4:
        return None
    a, b = cluster2(on)
    if b < 1.8 * a:
        unit = float(np.median(on))
        dash_th = 2 * unit
    else:
        unit, dash_th = a, (a + b) / 2
    dash_th = dash_ms / 1000 if dash_ms else dash_th
    letter_th = letter_ms / 1000 if letter_ms else 2 * unit
    word_th = word_ms / 1000 if word_ms else 5 * unit
    toks, cur = [], ""
    for s, d in runs:
        if s:
            cur += "-" if d > dash_th else "."
        else:
            if d < letter_th:
                continue
            if cur:
                toks.append(cur)
                cur = ""
            if loop_units and d >= loop_units * unit:
                toks.append("|")
            elif d >= word_th:
                toks.append("/")
    if cur:
        toks.append(cur)
    while toks and toks[0] in ("/", "|"):
        toks.pop(0)
    while toks and toks[-1] in ("/", "|"):
        toks.pop()
    res = dict(toks=toks, text=decode(toks), unit=unit, cycle=None, runs=runs, th=(dash_th, letter_th, word_th))
    p = find_period(toks)
    if p:
        cyc = [Counter(toks[j::p]).most_common(1)[0][0] for j in range(p)]
        seps = [i for i, c in enumerate(cyc) if c in "/|"]
        bars = [i for i in seps if cyc[i] == "|"]
        pivot = bars[-1] if bars else (seps[0] if len(seps) == 1 else None)
        if pivot is not None:
            cyc = cyc[pivot + 1:] + cyc[:pivot + 1]
        while cyc and cyc[-1] in "/|":
            cyc.pop()
        res.update(cycle=cyc, p=p, n=len(toks), aligned=pivot is not None)
    return res


def report(r):
    if not r:
        return "Waiting for signal..."
    lines = [f"Morse : {' '.join(r['toks'])}", f"Text  : {r['text']}", f"Unit  : {r['unit'] * 1000:.0f} ms",
             "Thr   : dash>%.0f letter>=%.0f word>=%.0f ms" % tuple(x * 1000 for x in r["th"]),
             "Runs  : " + " ".join(f"{'#' if st else '_'}{d * 1000:.0f}" for st, d in r["runs"][-24:])]
    if r["cycle"]:
        tag = "" if r["aligned"] else "  [start unknown]"
        lines.append(f"Repeat: {' '.join(r['cycle'])} -> {decode(r['cycle']).strip()}  (x{r['n'] / r['p']:.1f}){tag}")
    else:
        lines.append("Repeat: not detected yet")
    return "\n".join(lines)


class Params(QWidget):
    def __init__(self):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.dash, self.letter, self.word = QSpinBox(), QSpinBox(), QSpinBox()
        for w, p in ((self.dash, "dash>"), (self.letter, "letter>="), (self.word, "word>=")):
            w.setRange(0, 10000)
            w.setSingleStep(50)
            w.setPrefix(p + " ")
            w.setSuffix(" ms")
            w.setSpecialValueText(p + " auto")
            lay.addWidget(w)
        self.loop = QSpinBox()
        self.loop.setRange(0, 60)
        self.loop.setValue(12)
        self.loop.setPrefix("loop>= ")
        self.loop.setSuffix(" u")
        lay.addWidget(self.loop)

    def kw(self):
        return dict(loop_units=self.loop.value(), dash_ms=self.dash.value(),
                    letter_ms=self.letter.value(), word_ms=self.word.value())


class Overlay(QWidget):
    done = Signal(object, object)

    def __init__(self, screen):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setCursor(Qt.CrossCursor)
        self.scr = screen
        self.setGeometry(screen.geometry())
        self.a = self.b = None

    def mousePressEvent(self, e):
        self.a = self.b = e.position().toPoint()
        self.update()

    def mouseMoveEvent(self, e):
        self.b = e.position().toPoint()
        self.update()

    def mouseReleaseEvent(self, e):
        if self.a is None:
            return
        r = QRect(self.a, self.b).normalized()
        if r.width() > 1 and r.height() > 1:
            self.done.emit(r, self.scr)
        else:
            self.done.emit(None, None)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.done.emit(None, None)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, 90))
        if self.a is not None:
            r = QRect(self.a, self.b).normalized()
            p.fillRect(r, QColor(0, 0, 0, 1))
            p.setPen(QPen(QColor(255, 60, 60), 2))
            p.drawRect(r)


class Plot(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(90)
        self.data = []

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 20, 20))
        d = self.data
        if len(d) < 2:
            return
        t0 = d[-1][0] - 10
        d = [x for x in d if x[0] >= t0]
        vs = [x[1] for x in d]
        lo, span = min(vs), max(max(vs) - min(vs), 1)
        w, h = self.width(), self.height()
        pts = QPolygonF([QPointF((x[0] - t0) / 10 * w, h - 4 - (x[1] - lo) / span * (h - 8)) for x in d])
        p.setPen(QColor(80, 220, 120))
        p.drawPolyline(pts)


class VideoTab(QWidget):
    def __init__(self):
        super().__init__()
        self.rect_, self.scr, self.samples, self.ovs = None, None, [], []
        self.cap = QTimer(self)
        self.cap.setTimerType(Qt.PreciseTimer)
        self.cap.setInterval(5)
        self.cap.timeout.connect(self.sample)
        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(300)
        self.ui_timer.timeout.connect(self.refresh)

        self.b_sel = QPushButton("Select region")
        self.b_run = QPushButton("Start")
        self.b_clr = QPushButton("Clear")
        self.par = Params()
        self.b_sel.clicked.connect(self.pick)
        self.b_run.clicked.connect(self.toggle)
        self.b_clr.clicked.connect(self.clear)
        self.status = QLabel("No region")
        self.plot = Plot()
        self.out = QLabel("")
        self.out.setWordWrap(True)
        self.out.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.out.setStyleSheet("font-family: monospace; font-size: 13px;")
        self.out.setAlignment(Qt.AlignTop | Qt.AlignLeft)

        row = QHBoxLayout()
        for w in (self.b_sel, self.b_run, self.b_clr):
            row.addWidget(w)
        lay = QVBoxLayout(self)
        lay.addLayout(row)
        lay.addWidget(self.par)
        lay.addWidget(self.status)
        lay.addWidget(self.plot)
        lay.addWidget(self.out, 1)

    def pick(self):
        self.ovs = [Overlay(s) for s in QGuiApplication.screens()]
        for o in self.ovs:
            o.done.connect(self.set_region)
            o.show()
            o.activateWindow()
            o.setFocus()

    def set_region(self, r, scr):
        for o in self.ovs:
            o.close()
        self.ovs = []
        if r:
            self.rect_, self.scr = r, scr
            self.status.setText(f"Region {r.width()}x{r.height()} @ {r.x()},{r.y()}")

    def sample(self):
        r = self.rect_
        img = self.scr.grabWindow(0, r.x(), r.y(), r.width(), r.height()).toImage()
        img = img.convertToFormat(QImage.Format_Grayscale8)
        bpl, h = img.bytesPerLine(), img.height()
        a = np.frombuffer(img.constBits(), np.uint8, bpl * h).reshape(h, bpl)[:, :img.width()]
        self.samples.append((time.perf_counter(), float(a.mean())))

    def toggle(self):
        if self.cap.isActive():
            self.cap.stop()
            self.ui_timer.stop()
            self.b_run.setText("Start")
            self.refresh()
        elif self.rect_:
            self.samples = []
            self.cap.start()
            self.ui_timer.start()
            self.b_run.setText("Stop")
        else:
            self.status.setText("Select a region first")

    def clear(self):
        self.samples = []
        self.plot.data = []
        self.plot.update()
        self.out.setText("")

    def refresh(self):
        self.plot.data = self.samples[-2500:]
        self.plot.update()
        self.out.setText(report(analyze(self.samples, **self.par.kw())))


class AudioTab(QWidget):
    SF = QAudioFormat.SampleFormat
    DT = {SF.UInt8: (np.uint8, 128.0, 128.0), SF.Int16: (np.int16, 0.0, 32768.0),
          SF.Int32: (np.int32, 0.0, 2147483648.0), SF.Float: (np.float32, 0.0, 1.0)}

    def __init__(self):
        super().__init__()
        self.samples, self.src, self.io, self.af, self.n, self.peak = [], None, None, None, 0, 0
        self.raw, self.pcm, self.tail = b"", np.zeros(0, np.float32), np.zeros(0, np.float32)
        self.cap = QTimer(self)
        self.cap.setInterval(20)
        self.cap.timeout.connect(self.poll)
        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(300)
        self.ui_timer.timeout.connect(self.refresh)

        self.dev = QComboBox()
        for d in QMediaDevices.audioInputs():
            self.dev.addItem(d.description(), d)
        self.freq = QSpinBox()
        self.freq.setRange(0, 20000)
        self.freq.setPrefix("tone ")
        self.freq.setSuffix(" Hz (0=any)")
        self.par = Params()
        self.b_run = QPushButton("Start")
        self.b_peak = QPushButton("Use peak")
        self.b_clr = QPushButton("Clear")
        self.b_run.clicked.connect(self.toggle)
        self.b_peak.clicked.connect(lambda: self.peak and self.freq.setValue(self.peak))
        self.b_clr.clicked.connect(self.clear)
        self.status = QLabel("Idle")
        self.plot = Plot()
        self.out = QLabel("")
        self.out.setWordWrap(True)
        self.out.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.out.setStyleSheet("font-family: monospace; font-size: 13px;")
        self.out.setAlignment(Qt.AlignTop | Qt.AlignLeft)

        row1, row2 = QHBoxLayout(), QHBoxLayout()
        row1.addWidget(self.dev, 1)
        row1.addWidget(self.b_run)
        row1.addWidget(self.b_clr)
        for w in (self.freq, self.b_peak):
            row2.addWidget(w)
        lay = QVBoxLayout(self)
        lay.addLayout(row1)
        lay.addLayout(row2)
        lay.addWidget(self.par)
        lay.addWidget(self.status)
        lay.addWidget(self.plot)
        lay.addWidget(self.out, 1)

    def toggle(self):
        if self.src:
            self.cap.stop()
            self.ui_timer.stop()
            self.src.stop()
            self.src = self.io = None
            self.b_run.setText("Start")
            self.refresh()
            return
        dev = self.dev.currentData()
        if dev is None:
            self.status.setText("No input device")
            return
        self.af = dev.preferredFormat()
        self.samples, self.raw, self.pcm, self.n = [], b"", np.zeros(0, np.float32), 0
        self.src = QAudioSource(dev, self.af, self)
        self.io = self.src.start()
        self.cap.start()
        self.ui_timer.start()
        self.b_run.setText("Stop")

    def clear(self):
        self.samples = []
        self.plot.data = []
        self.plot.update()
        self.out.setText("")

    def poll(self):
        self.raw += bytes(self.io.readAll())
        dt, off, sc = self.DT[self.af.sampleFormat()]
        ch = self.af.channelCount()
        u = ch * np.dtype(dt).itemsize
        k = len(self.raw) // u * u
        if not k:
            return
        x = np.frombuffer(self.raw[:k], dt).reshape(-1, ch)[:, 0].astype(np.float32)
        self.raw = self.raw[k:]
        x = (x - off) / sc
        self.tail = np.concatenate([self.tail, x])[-16384:]
        self.pcm = np.concatenate([self.pcm, x])
        rate = self.af.sampleRate()
        F = max(1, round(rate * 0.01))
        m = len(self.pcm) // F
        if not m:
            return
        fr = self.pcm[:m * F].reshape(m, F)
        self.pcm = self.pcm[m * F:]
        f0 = self.freq.value()
        if f0:
            w = np.hanning(F).astype(np.float32)
            ref = w * np.exp(-2j * np.pi * f0 * np.arange(F) / rate)
            mag = np.abs(fr @ ref) * 2 / w.sum()
        else:
            mag = np.sqrt((fr ** 2).mean(axis=1))
        db = 20 * np.log10(mag + 1e-6)
        t = (self.n + F * np.arange(1, m + 1)) / rate
        self.n += m * F
        self.samples.extend(zip(t.tolist(), db.tolist()))

    def refresh(self):
        self.plot.data = self.samples[-2500:]
        self.plot.update()
        y = self.tail[-8192:]
        if self.af and len(y) >= 4096:
            s = np.abs(np.fft.rfft(y * np.hanning(len(y))))
            f = np.fft.rfftfreq(len(y), 1 / self.af.sampleRate())
            ok = f > 100
            self.peak = int(f[ok][s[ok].argmax()])
            self.status.setText(f"peak {self.peak} Hz | {len(self.samples)} frames")
        self.out.setText(report(analyze(self.samples, min_contrast=10, **self.par.kw())))


class Main(QTabWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Morse Scanner")
        self.setWindowFlag(Qt.WindowStaysOnTopHint)
        self.resize(700, 420)
        self.addTab(VideoTab(), "Video")
        self.addTab(AudioTab(), "Audio")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Main()
    w.show()
    sys.exit(app.exec())