import sys, time, json
from difflib import SequenceMatcher
from collections import Counter
import numpy as np
from PySide6.QtCore import Qt, QRect, QPointF, QRectF, QTimer, Signal, QSize
from PySide6.QtGui import QColor, QCursor, QFont, QGuiApplication, QImage, QPainter, QPen, QPolygonF
from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QScrollArea, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

_T = ("A .-,B -...,C -.-.,D -..,E .,F ..-.,G --.,H ....,I ..,J .---,K -.-,L .-..,M --,N -.,O ---,P .--.,"
      "Q --.-,R .-.,S ...,T -,U ..-,V ...-,W .--,X -..-,Y -.--,Z --..,0 -----,1 .----,2 ..---,3 ...--,"
      "4 ....-,5 .....,6 -....,7 --...,8 ---..,9 ----.")
REV = {c: l for l, c in (x.split() for x in _T.split(","))}


CODE = {l: c for c, l in REV.items()}
LET = {c: l for c, l in REV.items() if l.isalpha()}
_F = dict(E=12.7, T=9.1, A=8.2, O=7.5, I=7.0, N=6.7, S=6.3, H=6.1, R=6.0, D=4.3, L=4.0, C=2.8, U=2.8, M=2.4,
          W=2.4, F=2.2, G=2.0, Y=2.0, P=1.9, B=1.5, V=1.0, K=0.8, J=0.15, X=0.15, Q=0.1, Z=0.07)
LOGP = {k: float(np.log(v / 100)) for k, v in _F.items()}


def segment(code, k=5):
    best = [[] for _ in range(len(code) + 1)]
    best[0] = [(0.0, "")]
    for i in range(1, len(code) + 1):
        c = []
        for n in range(1, 5):
            if i >= n and code[i - n:i] in LET:
                l = LET[code[i - n:i]]
                c += [(sc + LOGP[l], txt + l) for sc, txt in best[i - n]]
        best[i] = sorted(c, reverse=True)[:k]
    return best[-1]


def decode(toks, seg=False):
    out = []
    for t in toks:
        if t == "/":
            out.append(" ")
        elif t == "|":
            out.append(" | ")
        elif t in REV:
            out.append(REV[t])
        elif seg and segment(t, 1):
            out.append(segment(t, 1)[0][1])
        else:
            out.append("?")
    return "".join(out)


def cluster2(x):
    lo, hi = min(x), max(x)
    for _ in range(20):
        a = [v for v in x if abs(v - lo) <= abs(v - hi)]
        b = [v for v in x if abs(v - lo) > abs(v - hi)]
        if not a or not b:
            break
        lo, hi = float(np.mean(a)), float(np.mean(b))
    return lo, hi


def gap_thresholds(off, unit):
    """Adaptively split OFF-gap durations into symbol/letter/word bands by
    finding natural breaks in log-space; falls back to unit multiples when
    there isn't enough data to split reliably."""
    if len(off) < 3:
        return 2 * unit, 5 * unit
    x = sorted(off)
    lx = np.log(x)
    gaps = np.diff(lx)
    step = max(float(np.median(gaps)) * 2.5, 0.5)
    breaks = [i for i, g in enumerate(gaps) if g > step]
    groups, start = [], 0
    for i in breaks:
        groups.append(x[start:i + 1])
        start = i + 1
    groups.append(x[start:])
    meds = [float(np.median(g)) for g in groups]
    if len(meds) == 1:
        return 2 * unit, 5 * unit
    if len(meds) == 2:
        lt = (meds[0] * meds[1]) ** 0.5
        return lt, lt
    lt = (meds[0] * meds[1]) ** 0.5
    wt = (meds[1] * meds[2]) ** 0.5
    return lt, wt


def same(a, b):
    return a == b or (len(a) > 5 and len(b) > 5 and SequenceMatcher(None, a, b).ratio() >= 0.8)


def medoid(items):
    return max(items, key=lambda a: (sum(same(a, b) for b in items), len(a)))


def find_period(t, tol=0.85):
    n = len(t)
    for p in range(1, n // 2 + 1):
        if sum(same(t[i], t[i + p]) for i in range(n - p)) / (n - p) >= tol:
            return p


def tokenize(runs, dash_th, letter_th, word_th, loop_th):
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
            if d >= loop_th:
                toks.append("|")
            elif d >= word_th:
                toks.append("/")
    if cur:
        toks.append(cur)
    while toks and toks[0] in ("/", "|"):
        toks.pop(0)
    while toks and toks[-1] in ("/", "|"):
        toks.pop()
    return toks


def analyze(samples, loop_units=12, min_run=0.025, min_contrast=12, dash_ms=0, letter_ms=0, word_ms=0, nogap=False):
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
    off = [d for s, d in runs if not s]
    if len(on) < 4:
        return None
    a, b = cluster2(on)
    if b < 1.8 * a:
        unit = float(np.median(on))
        dash_th = 2 * unit
    else:
        unit, dash_th = a, (a + b) / 2
    dash_th = dash_ms / 1000 if dash_ms else dash_th
    lt_auto, wt_auto = gap_thresholds(off, unit)
    letter_th = letter_ms / 1000 if letter_ms else lt_auto
    word_th = word_ms / 1000 if word_ms else wt_auto
    if nogap:
        letter_th = word_th
    toks = tokenize(runs, dash_th, letter_th, word_th, loop_units * unit if loop_units else 1e9)
    res = dict(toks=toks, text=decode(toks, nogap), unit=unit, cycle=None, runs=runs, th=(dash_th, letter_th, word_th))
    seps = [c for c in toks if c in "/|"]
    ext = toks + seps[-1:]
    p = find_period(ext)
    cyc = None
    if p:
        cyc = [medoid(ext[j::p]) for j in range(p)]
        seps = [i for i, c in enumerate(cyc) if c in "/|"]
        bars = [i for i in seps if cyc[i] == "|"]
        pivot = bars[-1] if bars else (seps[0] if len(seps) == 1 else None)
        if pivot is not None:
            cyc = cyc[pivot + 1:] + cyc[:pivot + 1]
        while cyc and cyc[-1] in "/|":
            cyc.pop()
        res.update(cycle=cyc, cycle_text=decode(cyc, nogap).strip(), p=p, n=len(ext), aligned=pivot is not None)
    if nogap:
        pool = [t for t in (cyc or toks) if t not in ("/", "|")]
        tok = max(pool, key=len, default="")
        res["alts"] = [t for _, t in segment(tok, 5)] if tok else []
    return res


def report(r):
    if not r:
        return "Waiting for signal..."
    lines = [f"Morse : {' '.join(r['toks'])}", f"Text  : {r['text']}", f"Unit  : {r['unit'] * 1000:.0f} ms",
             "Thr   : dash>%.0f letter>=%.0f word>=%.0f ms" % tuple(x * 1000 for x in r["th"]),
             "Runs  : " + " ".join(f"{'#' if st else '_'}{d * 1000:.0f}" for st, d in r["runs"][-24:])]
    if r["cycle"]:
        tag = "" if r["aligned"] else "  [start unknown]"
        lines.append(f"Repeat: {' '.join(r['cycle'])} -> {r['cycle_text']}  (x{r['n'] / r['p']:.1f}){tag}")
    else:
        lines.append("Repeat: not detected yet")
    if r.get("alts"):
        lines.append("Alts  : " + " | ".join(r["alts"]))
    return "\n".join(lines)


def clusters(v, tol=1.4):
    v = sorted(v)
    out = [[v[0]]]
    for x in v[1:]:
        if x > tol * np.mean(out[-1]):
            out.append([x])
        else:
            out[-1].append(x)
    return [float(np.mean(c)) for c in out]


def mids(c):
    return [(a + b) / 2 for a, b in zip(c, c[1:])]


def match(D, exp):
    if not D:
        return 0.0
    best = 0.0
    for sep in ("", " "):
        cyc = exp + sep
        for r in range(len(cyc)):
            ref = (cyc[r:] + cyc * (len(D) // len(cyc) + 2))[:len(D)]
            best = max(best, SequenceMatcher(None, D, ref).ratio())
    return best


def fit_thresholds(samples, expected, min_contrast=12):
    exp = " ".join(expected.upper().split())
    if not exp or any(c != " " and c not in REV.values() for c in exp):
        return None
    r = analyze(samples, 0, min_contrast=min_contrast)
    if not r:
        return None
    runs = r["runs"]
    on = [d for s, d in runs if s]
    off = [d for s, d in runs if not s]
    if not on or not off:
        return None
    oc, fc = clusters(on), clusters(off)
    best = None
    for dt in mids(oc) + [0.0, 1e9]:
        for lt in mids(fc) + [0.0]:
            for wt in mids(fc) + [1e9]:
                if wt < lt:
                    continue
                toks = tokenize(runs, dt, lt, wt, 1e9)
                if len(toks) > 4:
                    toks = toks[1:-1]
                sc = match(decode(toks).strip(), exp)
                if best is None or sc > best[0] + 1e-9:
                    best = (sc, dt, lt, wt)
    ms = lambda x: max(1, min(10000, round(x * 1000)))
    exp_sym = " ".join("".join(CODE[c] for c in w) for w in exp.split())
    bn = None
    for dt in mids(oc) + [0.0, 1e9]:
        for wt in mids(fc) + [1e9]:
            toks = tokenize(runs, dt, wt, wt, 1e9)
            sc = match("".join(" " if t in ("/", "|") else t for t in toks).strip(), exp_sym)
            if bn is None or sc > bn[0] + 1e-9:
                bn = (sc, dt, wt)
    if bn[0] > best[0] + 0.02:
        return dict(score=bn[0], dash_ms=ms(bn[1]), letter_ms=0, word_ms=ms(bn[2]), nogap=True)
    return dict(score=best[0], dash_ms=ms(best[1]), letter_ms=ms(best[2]), word_ms=ms(best[3]), nogap=False)


def export_payload(samples, par, text):
    return dict(
        version=1,
        text=text,
        samples=samples,
        config=dict(dash_ms=par.dash.value(), letter_ms=par.letter.value(), word_ms=par.word.value(),
                    loop_units=par.loop.value(), nogap=par.nogap.isChecked(), expected=par.expected.text()),
    )


def apply_import(data, par):
    c = data.get("config", {})
    par.dash.setValue(c.get("dash_ms", 0))
    par.letter.setValue(c.get("letter_ms", 0))
    par.word.setValue(c.get("word_ms", 0))
    par.loop.setValue(c.get("loop_units", 12))
    par.nogap.setChecked(c.get("nogap", False))
    par.expected.setText(c.get("expected", ""))
    return [tuple(s) for s in data.get("samples", [])]


LINES = [("dash", 0, QColor(255, 170, 50)), ("letter", 1, QColor(80, 220, 120)), ("word", 1, QColor(220, 80, 220))]


class DurationPlot(QWidget):
    def __init__(self, par):
        super().__init__()
        self.par, self.drag = par, None
        self.setMinimumHeight(130)
        self.setMouseTracking(True)

    def lohi(self):
        d = [x[1] * 1000 for x in self.par.runs]
        return (max(min(d) * 0.7, 5.0), max(d) * 1.4) if d else None

    def px(self, ms, rng):
        return 30 + (np.log(ms) - np.log(rng[0])) / (np.log(rng[1]) - np.log(rng[0])) * (self.width() - 40)

    def ms_at(self, x, rng):
        f = (x - 30) / (self.width() - 40)
        return float(np.exp(np.log(rng[0]) + f * (np.log(rng[1]) - np.log(rng[0]))))

    def hit(self, pos):
        rng = self.lohi()
        if not rng:
            return None
        lane = 0 if pos.y() < self.height() / 2 else 1
        best = None
        for k, (_, ln, _) in enumerate(LINES):
            v = self.par.th[k] * 1000
            if ln != lane or not (rng[0] < v < rng[1]) or (k == 1 and self.par.th[1] == self.par.th[2]):
                continue
            dx = abs(self.px(v, rng) - pos.x())
            if dx < 10 and (best is None or dx < best[0]):
                best = (dx, k)
        return best[1] if best else None

    def mousePressEvent(self, e):
        self.drag = self.hit(e.position())

    def mouseMoveEvent(self, e):
        rng = self.lohi()
        if self.drag is None or not rng:
            self.setCursor(Qt.SizeHorCursor if self.hit(e.position()) is not None else Qt.ArrowCursor)
            return
        ms = max(1, min(10000, round(self.ms_at(e.position().x(), rng))))
        self.par.set_th(self.drag, ms)

    def mouseReleaseEvent(self, e):
        self.drag = None

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(20, 20, 20))
        rng = self.lohi()
        w, h = self.width(), self.height()
        if not rng:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignCenter, "record a signal to see durations")
            return
        mid = h / 2
        for t in (20, 50, 100, 200, 500, 1000, 2000, 5000):
            if rng[0] < t < rng[1]:
                x = self.px(t, rng)
                p.setPen(QColor(45, 45, 45))
                p.drawLine(QPointF(x, 0), QPointF(x, h - 12))
                p.setPen(QColor(120, 120, 120))
                p.drawText(QPointF(x - 12, h - 1), f"{t}")
        p.setPen(QColor(70, 70, 70))
        p.drawLine(QPointF(0, mid), QPointF(w, mid))
        p.setPen(QColor(150, 150, 150))
        p.drawText(QPointF(2, 12), "ON  (dot | dash)")
        p.drawText(QPointF(2, mid + 12), "OFF (symbol | letter | word)")
        lane_h = mid - 32
        p.setPen(Qt.NoPen)
        for i, (st, d) in enumerate(self.par.runs):
            y = (14 if st else mid + 14) + ((i * 37) % 100) / 100 * lane_h
            p.setBrush(QColor(80, 200, 255, 160) if st else QColor(255, 120, 200, 160))
            p.drawEllipse(QPointF(self.px(d * 1000, rng), y), 3.5, 3.5)
        for k, (name, ln, col) in enumerate(LINES):
            v = self.par.th[k] * 1000
            if not (rng[0] < v < rng[1]) or (k == 1 and self.par.th[1] == self.par.th[2]):
                continue
            x = self.px(v, rng)
            y0, y1 = (0, mid) if ln == 0 else (mid, h - 12)
            p.setPen(QPen(col, 2))
            p.drawLine(QPointF(x, y0), QPointF(x, y1))
            tx = x + 4 if x < w - 90 else x - 84
            p.drawText(QPointF(tx, y1 - 4), f"{name} {v:.0f}")


class Timeline(QWidget):
    PX_PER_SEC = 150

    def __init__(self, par):
        super().__init__()
        self.par = par
        self.setMinimumHeight(70)

    def sizeHint(self):
        w = 8 + sum(max(2.0, d * self.PX_PER_SEC) for _, d in self.par.runs)
        return QSize(max(int(w), 200), 70)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 20, 20))
        runs = self.par.runs
        if not runs:
            return
        dash_th, letter_th, word_th = self.par.th
        h = self.height()
        f = QFont()
        f.setBold(True)
        p.setFont(f)
        x, cur, xs, xe = 4.0, "", 0.0, 0.0

        def label(c):
            if c in REV:
                return REV[c]
            sg = segment(c, 1) if self.par.nogap.isChecked() else None
            return sg[0][1] if sg else "?"

        def flush():
            if cur:
                p.setPen(QColor(255, 255, 255))
                p.drawText(QRectF(xs, 38, xe - xs, 22), Qt.AlignCenter | Qt.TextDontClip, label(cur))

        for st, d in runs:
            wp = max(2.0, d * self.PX_PER_SEC)
            if st:
                if not cur:
                    xs = x
                sym = "-" if d > dash_th else "."
                cur += sym
                xe = x + wp
                p.fillRect(QRectF(x, 6, wp, 24), QColor(255, 170, 50) if sym == "-" else QColor(80, 200, 255))
            else:
                col = QColor(80, 80, 80) if d < letter_th else QColor(80, 220, 120) if d < word_th else QColor(220, 80, 220)
                p.fillRect(QRectF(x, 16, wp, 5), col)
                if d >= letter_th:
                    flush()
                    cur = ""
            x += wp
        flush()


class Params(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.runs, self.th = [], (0.0, 0.0, 0.0)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        r1, r2 = QHBoxLayout(), QHBoxLayout()
        self.dash, self.letter, self.word = QSpinBox(), QSpinBox(), QSpinBox()
        for w, p in ((self.dash, "dash>"), (self.letter, "letter>="), (self.word, "word>=")):
            w.setRange(0, 10000)
            w.setSingleStep(50)
            w.setPrefix(p + " ")
            w.setSuffix(" ms")
            w.setSpecialValueText(p + " auto")
            r1.addWidget(w)
        self.loop = QSpinBox()
        self.loop.setRange(0, 60)
        self.loop.setValue(12)
        self.loop.setPrefix("loop>= ")
        self.loop.setSuffix(" u")
        r1.addWidget(self.loop)
        self.b_auto = QPushButton("Auto")
        self.b_auto.clicked.connect(self.reset)
        r1.addWidget(self.b_auto)
        self.nogap = QCheckBox("No letter gaps")
        self.nogap.setToolTip("Signal has no gaps between letters: split each loop into letters by search")
        self.expected = QLineEdit()
        self.expected.setPlaceholderText("known text of the recording, e.g. SOS")
        self.b_cal = QPushButton("Calibrate")
        r2.addWidget(self.nogap)
        r2.addWidget(self.expected, 1)
        r2.addWidget(self.b_cal)
        self.g1, self.g2 = DurationPlot(self), Timeline(self)
        self.g2_scroll = QScrollArea()
        self.g2_scroll.setWidget(self.g2)
        self.g2_scroll.setWidgetResizable(False)
        self.g2_scroll.setFixedHeight(90)
        self.g2_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.g2_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        lay.addLayout(r1)
        lay.addLayout(r2)
        lay.addWidget(self.g1)
        lay.addWidget(self.g2_scroll)
        for w in (self.dash, self.letter, self.word, self.loop):
            w.valueChanged.connect(lambda _=None: self.changed.emit())
        self.nogap.toggled.connect(lambda _=None: self.changed.emit())

    def kw(self):
        return dict(loop_units=self.loop.value(), dash_ms=self.dash.value(),
                    letter_ms=self.letter.value(), word_ms=self.word.value(), nogap=self.nogap.isChecked())

    def set_th(self, k, ms):
        (self.dash, self.letter, self.word)[k].setValue(ms)

    def reset(self):
        for w in (self.dash, self.letter, self.word):
            w.setValue(0)

    def set_result(self, r):
        self.runs, self.th = (r["runs"], r["th"]) if r else ([], (0.0, 0.0, 0.0))
        self.g1.update()
        sb = self.g2_scroll.horizontalScrollBar()
        was_at_end = sb.value() >= sb.maximum() - 4
        self.g2.resize(self.g2.sizeHint())
        self.g2.update()
        if was_at_end:
            sb.setValue(sb.maximum())

    def calibrate(self, samples, status, min_contrast):
        r = fit_thresholds(samples, self.expected.text(), min_contrast)
        if not r:
            status.setText("Calibration failed: record the known signal first; expected text = letters/digits/spaces")
            return False
        self.nogap.blockSignals(True)
        self.nogap.setChecked(r["nogap"])
        self.nogap.blockSignals(False)
        self.dash.setValue(r["dash_ms"])
        self.letter.setValue(r["letter_ms"])
        self.word.setValue(r["word_ms"])
        warn = "" if r["score"] >= 0.8 else "  (poor match - re-record)"
        mode = ", no letter gaps" if r["nogap"] else ""
        status.setText(f"Calibrated, {r['score'] * 100:.0f}% match{mode}{warn}")
        return True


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
        self.preview_timer = QTimer(self)
        self.preview_timer.setInterval(150)
        self.preview_timer.timeout.connect(self.update_preview)

        self.b_sel = QPushButton("Select region")
        self.b_run = QPushButton("Start")
        self.b_clr = QPushButton("Clear")
        self.b_exp = QPushButton("Export")
        self.b_imp = QPushButton("Import")
        self.par = Params()
        self.par.changed.connect(self.refresh)
        self.par.b_cal.clicked.connect(lambda: self.par.calibrate(self.samples, self.status, 12) and self.refresh())
        self.b_sel.clicked.connect(self.pick)
        self.b_run.clicked.connect(self.toggle)
        self.b_clr.clicked.connect(self.clear)
        self.b_exp.clicked.connect(self.export_)
        self.b_imp.clicked.connect(self.import_)
        self.status = QLabel("No region")
        self.plot = Plot()
        self.out = QLabel("")
        self.out.setWordWrap(True)
        self.out.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.out.setStyleSheet("font-family: monospace; font-size: 13px;")
        self.out.setAlignment(Qt.AlignTop | Qt.AlignLeft)

        self.avg_swatch = QLabel()
        self.avg_swatch.setFixedSize(60, 40)
        self.avg_swatch.setStyleSheet("background-color:#222; border:1px solid #555;")
        self.raw_preview = QLabel()
        self.raw_preview.setFixedSize(160, 90)
        self.raw_preview.setStyleSheet("background-color:#000; border:1px solid #555;")

        row = QHBoxLayout()
        for w in (self.b_sel, self.b_run, self.b_clr, self.b_exp, self.b_imp):
            row.addWidget(w)
        prev_row = QHBoxLayout()
        prev_row.addWidget(QLabel("Avg colour:"))
        prev_row.addWidget(self.avg_swatch)
        prev_row.addWidget(QLabel("Raw capture:"))
        prev_row.addWidget(self.raw_preview)
        prev_row.addStretch(1)
        lay = QVBoxLayout(self)
        lay.addLayout(row)
        lay.addLayout(prev_row)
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
            self.preview_timer.start()

    def update_preview(self):
        if not self.rect_:
            return
        r = self.rect_
        pix = self.scr.grabWindow(0, r.x(), r.y(), r.width(), r.height())
        img = pix.toImage().convertToFormat(QImage.Format_RGB32)
        bpl = img.bytesPerLine()
        buf = np.frombuffer(img.constBits(), np.uint8, bpl * img.height()).reshape(img.height(), bpl)
        px = buf[:, :img.width() * 4].reshape(img.height(), img.width(), 4)
        b, g, rr = float(px[:, :, 0].mean()), float(px[:, :, 1].mean()), float(px[:, :, 2].mean())
        self.avg_swatch.setStyleSheet(f"background-color: rgb({int(rr)},{int(g)},{int(b)}); border:1px solid #555;")
        self.raw_preview.setPixmap(pix.scaled(160, 90, Qt.KeepAspectRatio, Qt.SmoothTransformation))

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

    def export_(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export capture", "morse_capture.json", "JSON (*.json)")
        if not path:
            return
        with open(path, "w") as f:
            json.dump(export_payload(self.samples, self.par, self.out.text()), f)
        self.status.setText(f"Exported to {path}")

    def import_(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import capture", "", "JSON (*.json)")
        if not path:
            return
        with open(path) as f:
            data = json.load(f)
        self.samples = apply_import(data, self.par)
        self.refresh()
        self.status.setText(f"Imported {path}")

    def refresh(self):
        self.plot.data = self.samples[-2500:]
        self.plot.update()
        r = analyze(self.samples, **self.par.kw())
        self.par.set_result(r)
        self.out.setText(report(r))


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
        self.par.changed.connect(self.refresh)
        self.par.b_cal.clicked.connect(lambda: self.par.calibrate(self.samples, self.status, 10) and self.refresh())
        self.b_run = QPushButton("Start")
        self.b_peak = QPushButton("Use peak")
        self.b_clr = QPushButton("Clear")
        self.b_exp = QPushButton("Export")
        self.b_imp = QPushButton("Import")
        self.b_run.clicked.connect(self.toggle)
        self.b_peak.clicked.connect(lambda: self.peak and self.freq.setValue(self.peak))
        self.b_clr.clicked.connect(self.clear)
        self.b_exp.clicked.connect(self.export_)
        self.b_imp.clicked.connect(self.import_)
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
        row1.addWidget(self.b_exp)
        row1.addWidget(self.b_imp)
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

    def export_(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export capture", "morse_capture.json", "JSON (*.json)")
        if not path:
            return
        with open(path, "w") as f:
            json.dump(export_payload(self.samples, self.par, self.out.text()), f)
        self.status.setText(f"Exported to {path}")

    def import_(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import capture", "", "JSON (*.json)")
        if not path:
            return
        with open(path) as f:
            data = json.load(f)
        self.samples = apply_import(data, self.par)
        self.refresh()
        self.status.setText(f"Imported {path}")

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
        if self.src and len(y) >= 4096:
            s = np.abs(np.fft.rfft(y * np.hanning(len(y))))
            f = np.fft.rfftfreq(len(y), 1 / self.af.sampleRate())
            ok = f > 100
            self.peak = int(f[ok][s[ok].argmax()])
            self.status.setText(f"peak {self.peak} Hz | {len(self.samples)} frames")
        r = analyze(self.samples, min_contrast=10, **self.par.kw())
        self.par.set_result(r)
        self.out.setText(report(r))


class Main(QTabWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Morse Scanner")
        self.setWindowFlag(Qt.WindowStaysOnTopHint)
        self.resize(760, 700)
        self.addTab(VideoTab(), "Video")
        self.addTab(AudioTab(), "Audio")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Main()
    w.show()
    sys.exit(app.exec())