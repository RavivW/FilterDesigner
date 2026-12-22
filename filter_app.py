"""filter_app.py - Filter design wizard (replaces the 'Filter' tab of dB_calculator_C.xlsx).

Flow:  1) response + approximation + implementation   2) order (manual / from spec)
       3) implementation details  ->  [Design]  ->  components + schematic + verification.
Run:   python filter_app.py
"""
import io, math, traceback
import numpy as np
import tkinter as tk
import customtkinter as ctk
from PIL import Image
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import designer as D
import schematics as S
import filterlib as fl

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

TOPO_NAMES = {"SK": "Sallen-Key", "MFB": "Multiple feedback (MFB)", "TIA": "Single op-amp (voltage input, inverting)", "SV3": "State-variable, 3 op-amps (inverting)"}
UNITS = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}


class ScrollFrame(tk.Frame):
    """plain Canvas + Scrollbar container (self.inner is the frame to fill)."""
    def __init__(self, master):
        super().__init__(master, bg="#ebebeb")
        self.canvas = tk.Canvas(self, highlightthickness=0, bg="#ebebeb")
        sb = tk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y"); self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg="#ebebeb")
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        for w in (self.canvas, self.inner):
            w.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(-1 * (e.delta // 120), "units"))
            w.bind("<Button-4>", lambda e: self.canvas.yview_scroll(-3, "units"))
            w.bind("<Button-5>", lambda e: self.canvas.yview_scroll(3, "units"))


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Filter Designer  v2.23  (+ microstrip PCB filters, openEMS export)")
        self.geometry("1380x860")
        self._set_icon()
        self.design = None
        self.verdict = None
        self.verdict0 = None
        self.edited = False
        self.gbw_hz = None
        self._imgs = []
        self._build_left()
        self._build_right()
        self._refresh_mode()

    def _set_icon(self):
        import os, sys
        here = os.path.dirname(os.path.abspath(__file__))
        ico = os.path.join(here, "filter_icon.ico")
        if not os.path.exists(ico): return
        try:
            if sys.platform.startswith("win"):
                self.iconbitmap(ico)
                self.after(300, lambda: self.iconbitmap(ico))   # customtkinter resets the icon at start-up
            else:
                from PIL import ImageTk
                self._icon_img = ImageTk.PhotoImage(Image.open(os.path.join(here, "filter_icon.png")).resize((64, 64)))
                self.iconphoto(True, self._icon_img)
        except Exception:
            pass

    # ------------------------------------------------------------------ left panel
    def _row(self, parent, label, widget_factory, row):
        lbl = ctk.CTkLabel(parent, text=label, anchor="w")
        lbl.grid(row=row, column=0, sticky="w", padx=(10, 4), pady=3)
        w = widget_factory(parent)
        w.grid(row=row, column=1, sticky="ew", padx=(0, 10), pady=3)
        self._lbl = getattr(self, "_lbl", {})
        self._lbl[id(w)] = lbl
        return w

    def _entry(self, parent, default, width=110):
        e = ctk.CTkEntry(parent, width=width)
        e.insert(0, str(default))
        return e

    def _freq(self, parent, val, unit):
        f = ctk.CTkFrame(parent, fg_color="transparent")
        e = ctk.CTkEntry(f, width=90); e.insert(0, str(val)); e.pack(side="left")
        m = ctk.CTkOptionMenu(f, values=list(UNITS), width=80); m.set(unit); m.pack(side="left", padx=4)
        f.e, f.m = e, m
        return f

    FIR_MAP = {"Kaiser window": "kaiser", "Hamming window": "hamming", "Hann window": "hann", "Blackman window": "blackman",
               "Rectangular window": "boxcar", "Equiripple (Parks-McClellan)": "remez", "Least squares": "firls"}

    def _build_left(self):
        left = ctk.CTkScrollableFrame(self, width=370)
        left.pack(side="left", fill="y", padx=8, pady=8)
        left.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(left, text="1  Filter type", font=("", 15, "bold")).grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(6, 2))
        self.resp = self._row(left, "Response", lambda p: ctk.CTkSegmentedButton(p, values=["LPF", "HPF", "BPF", "BSF"], command=lambda _: self._refresh_mode()), 1); self.resp.set("LPF")
        self.approx = self._row(left, "Approximation", lambda p: ctk.CTkOptionMenu(p, values=["Butterworth", "Chebyshev", "Chebyshev II", "Elliptic", "Bessel"], command=lambda _: self._refresh_mode()), 2)
        self.impl = self._row(left, "Implementation", lambda p: ctk.CTkOptionMenu(p, values=["Active", "Passive LC", "Digital IIR", "Digital FIR"], command=lambda _: self._refresh_mode()), 3); self.impl.set("Active")

        ctk.CTkLabel(left, text="2  Order", font=("", 15, "bold")).grid(row=4, column=0, columnspan=2, sticky="w", padx=10, pady=(14, 2))
        self.order_mode = self._row(left, "Order", lambda p: ctk.CTkSegmentedButton(p, values=["Manual", "From spec"], command=lambda _: self._refresh_mode()), 5); self.order_mode.set("Manual")
        self.order = self._row(left, "n =", lambda p: ctk.CTkComboBox(p, values=[str(i) for i in range(1, 13)]), 6); self.order.set("4")
        self.f0 = self._row(left, "Pass-band edge F0", lambda p: self._freq(p, 1, "kHz"), 7)
        self.f2 = self._row(left, "Upper band edge F2", lambda p: self._freq(p, 1.2, "kHz"), 8)
        self.a0 = self._row(left, "Att. at F0 [dB]", lambda p: self._entry(p, "3.0103"), 9)
        self.fh = self._row(left, "Stop-band edge Fh", lambda p: self._freq(p, 5, "kHz"), 10)
        self.fh2 = self._row(left, "Upper stop edge Fs2", lambda p: self._freq(p, 5, "kHz"), 11)
        self.ah = self._row(left, "Att. at Fh [dB]", lambda p: self._entry(p, 40), 12)
        self.ripple = self._row(left, "Ripple [dB]", lambda p: self._entry(p, 0.5), 13)
        self.rs = self._row(left, "Stop-band att. Rs [dB]", lambda p: self._entry(p, 40), 14)
        self.lbl_order = ctk.CTkLabel(left, text="", text_color="#555", anchor="w", justify="left", wraplength=330)
        self.lbl_order.grid(row=15, column=0, columnspan=2, sticky="w", padx=10)

        ctk.CTkLabel(left, text="3  Implementation", font=("", 15, "bold")).grid(row=16, column=0, columnspan=2, sticky="w", padx=10, pady=(14, 2))
        self.topo = self._row(left, "Topology", lambda p: ctk.CTkOptionMenu(p, values=["Sallen-Key", "MFB", "1-Op-Amp", "SV 3-OA"]), 17); self.topo.set("Sallen-Key")
        self.notch = self._row(left, "Notch stage", lambda p: ctk.CTkOptionMenu(p, values=["4 op-amps", "1 OA twin-T", "1 OA inv."]), 18); self.notch.set("4 op-amps")
        self.rz = self._row(left, "Resistor level [kΩ]", lambda p: self._entry(p, 10), 19)
        self.gain = self._row(left, "Total gain [dB]", lambda p: self._entry(p, 0), 20)
        self.cser = self._row(left, "Capacitor series", lambda p: ctk.CTkOptionMenu(p, values=["E6", "E12", "E24"]), 21); self.cser.set("E12")
        self.rser = self._row(left, "Resistor series", lambda p: ctk.CTkOptionMenu(p, values=["E24", "E48", "E96"]), 22); self.rser.set("E96")
        self.gbw = self._row(left, "Op-amp GBW (check)", lambda p: self._freq(p, 0, "MHz"), 23)
        self.ladder = self._row(left, "Ladder", lambda p: ctk.CTkSegmentedButton(p, values=["π", "T"]), 24); self.ladder.set("π")
        self.rsrc = self._row(left, "Impedance R [Ω]", lambda p: self._entry(p, 50), 25)
        self.lcser = self._row(left, "L/C series", lambda p: ctk.CTkOptionMenu(p, values=["E12", "E24", "E48", "E96"]), 26); self.lcser.set("E24")

        self.dfs = self._row(left, "Sampling rate fs", lambda p: self._freq(p, 48, "kHz"), 27)
        self.dfmt = self._row(left, "Coefficient format", lambda p: ctk.CTkOptionMenu(p, values=["float64", "float32", "Q15", "Q31"]), 28); self.dfmt.set("float32")
        self.btn = ctk.CTkButton(left, text="Design", height=40, font=("", 15, "bold"), command=self.run_design)
        self.btn.grid(row=29, column=0, columnspan=2, sticky="ew", padx=10, pady=18)
        self.status = ctk.CTkLabel(left, text="", anchor="w", justify="left", wraplength=330)
        self.status.grid(row=30, column=0, columnspan=2, sticky="w", padx=10)
        ctk.CTkButton(left, text="Components window", command=lambda: self.open_comp_window()).grid(row=31, column=0, columnspan=2, sticky="ew", padx=10, pady=(10, 4))
        ctk.CTkButton(left, text="Microstrip PCB filters (1-50 GHz) ...", fg_color="#6a4c93", hover_color="#563d7c", command=self.open_pcb).grid(row=33, column=0, columnspan=2, sticky="ew", padx=10, pady=(14, 4))
        self.btn_exp = ctk.CTkButton(left, text="Export coefficients (text / CSV + C)", command=self.export_coeffs)
        self.btn_exp.grid(row=32, column=0, columnspan=2, sticky="ew", padx=10, pady=(4, 4))

    def open_pcb(self):
        import pcb_gui
        w = getattr(self, "_pcbwin", None)
        if w is not None and w.winfo_exists(): w.lift(); return
        self._pcbwin = pcb_gui.PcbWindow(self)

    def _refresh_mode(self):
        spec_mode = self.order_mode.get() == "From spec"
        ap = self.approx.get()
        cheb = ap in ("Chebyshev", "Elliptic")
        butter = ap == "Butterworth"
        zero = ap in ("Chebyshev II", "Elliptic")
        bp = self.resp.get() in ("BPF", "BSF")
        active = self.impl.get() == "Active"
        fir = self.impl.get() == "Digital FIR"
        dig = self.impl.get() in ("Digital IIR", "Digital FIR")
        IIR_AP = ["Butterworth", "Chebyshev", "Chebyshev II", "Elliptic", "Bessel"]
        FIR_AP = list(self.FIR_MAP)
        if fir and not getattr(self, "_ap_fir", False):
            self._ap_saved = self.approx.get(); self.approx.configure(values=FIR_AP); self.approx.set("Kaiser window"); self._ap_fir = True
            self.order.configure(values=["31", "51", "63", "101", "127", "201", "255", "401"]); self.order.set("101")
        elif not fir and getattr(self, "_ap_fir", False):
            self.approx.configure(values=IIR_AP); self.approx.set(getattr(self, "_ap_saved", "Butterworth")); self._ap_fir = False
            self.order.configure(values=[str(i) for i in range(1, 13)]); self.order.set("4")
        ap = self.approx.get(); cheb = ap in ("Chebyshev", "Elliptic"); butter = ap == "Butterworth"; zero = ap in ("Chebyshev II", "Elliptic")
        if fir: cheb = butter = zero = False
        self._lbl[id(self.approx)].configure(text="FIR method" if fir else "Approximation")
        self._lbl[id(self.order)].configure(text="Taps =" if fir else "n =")

        def show(w, on):
            lbl = self._lbl[id(w)]
            if on: w.grid(); lbl.grid()
            else: w.grid_remove(); lbl.grid_remove()
        show(self.order, not spec_mode)
        show(self.fh, spec_mode or fir); show(self.ah, spec_mode or fir)
        show(self.a0, spec_mode and (butter or ap == "Chebyshev II"))
        show(self.ripple, cheb or fir)
        show(self.rs, zero and not spec_mode)
        show(self.f2, bp); show(self.fh2, bp and (spec_mode or fir))
        if bp:
            self._lbl[id(self.f0)].configure(text="Lower band edge F1")
            self._lbl[id(self.fh)].configure(text="Lower stop edge Fs1" if self.resp.get() == "BPF" else "Stop edge Fs1 (>F1)")
            self._lbl[id(self.fh2)].configure(text="Upper stop edge Fs2" if self.resp.get() == "BPF" else "Stop edge Fs2 (<F2)")
            self._lbl[id(self.a0)].configure(text="Att. at F1, F2 [dB]")
            self._lbl[id(self.ah)].configure(text="Att. at Fs1, Fs2 [dB]")
        else:
            self._lbl[id(self.fh)].configure(text="Stop-band edge Fh")
            self._lbl[id(self.ah)].configure(text="Att. at Fh [dB]")
            self._lbl[id(self.a0)].configure(text="Att. at F0 [dB]")
            self._lbl[id(self.f0)].configure(text="Stop-band edge Fs" if (ap == "Chebyshev II" and not spec_mode) else "Pass-band edge F0")
        show(self.topo, active and not zero and not bp); show(self.notch, active and zero and not bp)
        show(self.rz, active); show(self.gain, active or dig)
        show(self.cser, active); show(self.rser, active); show(self.gbw, active)
        passive = not active and not dig
        show(self.ladder, passive); show(self.rsrc, passive); show(self.lcser, passive)
        show(self.dfs, dig); show(self.dfmt, dig)
        if dig: self.btn_exp.grid()
        else: self.btn_exp.grid_remove()
        hp = self.resp.get() == "HPF"
        note = {"Butterworth": "F0 = frequency where the attenuation equals 'Att. at F0' (3.01 dB = the -3 dB point).",
                "Chebyshev": "F0 = edge of the ripple band (not the -3 dB point).",
                "Chebyshev II": "Flat pass-band, equiripple stop-band. Manual: F = stop-band edge (att. >= Rs). From spec: Att. at Fh = Rs.",
                "Elliptic": "F0 = pass-band (ripple) edge; the stop-band edge is a result. From spec: Att. at Fh = Rs. Active only (notch biquads: 4 op-amps = state-variable; 1 OA twin-T = bootstrapped twin-T, gain >= 1; 1 OA inv. = inverting type, gain <= 1); passive LC: odd orders only (3,5,7,...) and use E48/E96 + fine tuning in the components window.",
                "Bessel": "F0 = exact -3 dB point."}.get(self.approx.get(), "")
        if fir:
            self.lbl_order.configure(text="Digital FIR, linear phase (constant delay), odd number of taps. Works for LPF, HPF, BPF and BSF. "
                                          "F = pass-band edge, Fs = stop-band edge, ripple = pass-band p-p, Att. = stop-band attenuation. "
                                          "Window methods have a fixed attenuation (Hann ~44, Hamming ~53, Blackman ~74 dB); Kaiser and "
                                          "equiripple reach any value. 'From spec' computes the taps; 'Manual' uses your tap count.")
        elif dig:
            self.lbl_order.configure(text="Digital IIR (cascade of biquads, bilinear transform with pre-warping). Same edge definitions as the analog "
                                          "filters; Chebyshev II / elliptic also work for BPF / BSF. Coefficients can be quantised (Q15 = Q2.14 int16, "
                                          "Q31 = Q2.30 int32) and edited in the components window (▲▼ = 1 LSB). Export gives a text/CSV file with C code.")
        elif bp:
            note = ("BPF / BSF: F1, F2 = band edges (centre = geometric mean). Edge definition follows the approximation "
                    "(Butterworth: attenuation 'Att.'; Chebyshev: ripple edge; Bessel: -3 dB). LP prototype order n gives 2n poles. "
                    "Active: BPF = MFB band-pass biquads (1 op-amp each), BSF = state-variable notch biquads (4 op-amps each); or passive LC. Butterworth / Chebyshev / Bessel, and for the PASSIVE BPF / BSF also Chebyshev II / Elliptic (odd prototype order; each zero becomes a zero pair). Use E96 for narrow bands.")
            self.lbl_order.configure(text=note)
        else:
            self.lbl_order.configure(text=note + ("  HPF: Fh < F0." if hp else "  LPF: Fh > F0."))

    # ------------------------------------------------------------------ right panel
    def _build_right(self):
        self.tabs = ctk.CTkTabview(self, command=self._on_tab)
        self.tabs.pack(side="left", fill="both", expand=True, padx=(0, 8), pady=8)
        self.t_sch = self.tabs.add("Schematic")
        self.t_ver = self.tabs.add("Verification")
        self.t_pul = self.tabs.add("Pulse response")
        self.pulse_dirty = False
        self.sch_dirty = False

        self._build_comp_window()

        # ---- Schematic
        self.sch_scroll = ScrollFrame(self.t_sch)
        self.sch_scroll.pack(fill="both", expand=True)
        self.sch_frame = self.sch_scroll.inner

        # ---- Verification
        top = ctk.CTkFrame(self.t_ver, fg_color="transparent"); top.pack(fill="both", expand=True)
        bar = ctk.CTkFrame(top, fg_color="transparent"); bar.pack(fill="x")
        self.show_ph = ctk.CTkCheckBox(bar, text="Phase", width=70, command=self._replot_keep); self.show_ph.select(); self.show_ph.pack(side="left", padx=4)
        self.show_gd = ctk.CTkCheckBox(bar, text="Group delay", width=100, command=self._replot_keep); self.show_gd.select(); self.show_gd.pack(side="left", padx=4)
        self.show_id = ctk.CTkCheckBox(bar, text="Ideal", width=70, command=self._replot_keep); self.show_id.select(); self.show_id.pack(side="left", padx=4)
        self.show_orig = ctk.CTkCheckBox(bar, text="As designed", width=100, command=self._replot_keep); self.show_orig.select(); self.show_orig.pack(side="left", padx=4)
        ctk.CTkButton(bar, text="Clear cursors", width=100, command=self._clear_cursors).pack(side="right", padx=4)
        bar2 = ctk.CTkFrame(top, fg_color="transparent"); bar2.pack(fill="x", pady=(2, 0))
        ctk.CTkLabel(bar2, text="Mouse:").pack(side="left", padx=(6, 2))
        self.mode = ctk.CTkSegmentedButton(bar2, values=["Cursors", "Zoom X", "Zoom Y", "Zoom XY", "Pan"])
        self.mode.set("Cursors"); self.mode.pack(side="left", padx=2)
        ctk.CTkButton(bar2, text="Auto Y", width=70, command=self.auto_y).pack(side="left", padx=(10, 2))
        ctk.CTkButton(bar2, text="Reset view", width=90, command=self.reset_view).pack(side="left", padx=2)
        ctk.CTkLabel(bar2, text="wheel: zoom X | Ctrl+wheel: zoom Y | double-click: reset",
                     text_color="#555").pack(side="left", padx=10)
        self.fig = Figure(figsize=(7, 5.2), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=top)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        for ev, fn in (("button_press_event", self._on_press), ("motion_notify_event", self._on_motion),
                       ("button_release_event", self._on_release), ("scroll_event", self._on_scroll)):
            self.canvas.mpl_connect(ev, fn)
        self.cursors = [None, None]            # frequencies [Hz] (continuous)
        self._drag = None
        self.axes = {}
        self.cur_box = ctk.CTkTextbox(self.t_ver, height=62, font=("Courier New", 12), wrap="none")
        self.cur_box.pack(fill="x", pady=(4, 0))
        self.ver_box = ctk.CTkTextbox(self.t_ver, height=120, font=("Courier New", 12), wrap="none")
        self.ver_box.pack(fill="x", pady=(4, 0))
        self._build_pulse_tab()

    # ------------------------------------------------------------------ floating components window
    def _build_comp_window(self):
        cw = self.cw = tk.Toplevel(self)
        cw.title("Components")
        cw.configure(bg="#ebebeb")
        cw.geometry("560x600")
        cw.minsize(330, 220)
        try: cw.transient(self)
        except Exception: pass
        cw.protocol("WM_DELETE_WINDOW", cw.withdraw)
        top = tk.Frame(cw, bg="#ebebeb"); top.pack(fill="x")
        tk.Button(top, text="Reset values", command=self.reset_values).pack(side="right", padx=6, anchor="n", pady=4)
        self.comp_hdr = tk.Label(top, text="", anchor="w", justify="left", font=("Courier New", 9), bg="#ebebeb")
        self.comp_hdr.pack(side="left", padx=6, pady=4)
        self.cw_status = tk.Label(cw, text="", anchor="w", justify="left", font=("Courier New", 9), bg="#ebebeb", fg="#333")
        self.cw_status.pack(fill="x", padx=6)
        tk.Label(cw, text="Enter = apply value | ▲▼ = next standard value (Verification / Pulse update live)",
                 anchor="w", fg="#555", bg="#ebebeb", font=("Arial", 8)).pack(fill="x", padx=6)
        self.comp_scroll = ScrollFrame(cw)
        self.comp_scroll.pack(fill="both", expand=True)
        self.comp_vars = {}
        cw.withdraw()

    def open_comp_window(self):
        cw = self.cw
        if not getattr(self, "_cw_placed", False):
            self.update_idletasks()
            mx, my, mw = self.winfo_rootx(), self.winfo_rooty(), self.winfo_width()
            x = mx + mw + 8
            if x + 560 > self.winfo_screenwidth(): x = max(0, self.winfo_screenwidth() - 570)
            cw.geometry(f"560x600+{x}+{my}")
            self._cw_placed = True
        cw.deiconify(); cw.lift()

    def _cw_status_update(self):
        if self.verdict is None: return
        lines = [self.status.cget("text")]
        for a, b, c in self.verdict.rows:
            lines.append(f"{c:<5} {a.split(' (')[0][:34]:<34} {b.split('  (')[0]}")
        self.cw_status.configure(text="\n".join(lines), fg="#b00020" if not self.verdict.ok else "#1b7f3b")

    # ------------------------------------------------------------------ pulse / step response tab
    def _build_pulse_tab(self):
        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
        t = self.t_pul
        bar = ctk.CTkFrame(t, fg_color="transparent"); bar.pack(fill="x")
        self.p_mode = ctk.CTkSegmentedButton(bar, values=["Pulse", "Step"], command=lambda _: self._pulse_mode_changed()); self.p_mode.set("Pulse")
        self.p_mode.pack(side="left", padx=6)
        self.p_ent = {}
        def field(label, key, default):
            ctk.CTkLabel(bar, text=label).pack(side="left", padx=(8, 2))
            e = ctk.CTkEntry(bar, width=78); e.insert(0, default); e.pack(side="left")
            e.bind("<Return>", lambda ev: self.update_pulse())
            self.p_ent[key] = e
        field("Amp [V]", "amp", "1"); field("Width", "width", "1ms"); field("Rise/fall", "rise", "20us")
        field("Delay", "delay", "200us"); field("Span", "span", "8ms")
        ctk.CTkButton(bar, text="Update", width=70, command=self.update_pulse).pack(side="left", padx=10)
        bar2 = ctk.CTkFrame(t, fg_color="transparent"); bar2.pack(fill="x", pady=(2, 0))
        self.p_in = ctk.CTkCheckBox(bar2, text="Input", width=70, command=lambda: self._pulse_replot(keep_view=True)); self.p_in.select(); self.p_in.pack(side="left", padx=6)
        self.p_id = ctk.CTkCheckBox(bar2, text="Ideal", width=70, command=lambda: self._pulse_replot(keep_view=True)); self.p_id.select(); self.p_id.pack(side="left", padx=6)
        self.p_or = ctk.CTkCheckBox(bar2, text="As designed", width=100, command=lambda: self._pulse_replot(keep_view=True)); self.p_or.select(); self.p_or.pack(side="left", padx=6)
        self.p_gb = ctk.CTkCheckBox(bar2, text="With op-amp GBW", width=130, command=lambda: self._pulse_replot(keep_view=True)); self.p_gb.select(); self.p_gb.pack(side="left", padx=6)
        ctk.CTkLabel(bar2, text="wheel: zoom X | Ctrl+wheel: zoom Y | double-click: reset | toolbar: pan / zoom box",
                     text_color="#555").pack(side="left", padx=10)
        self.pfig = Figure(figsize=(7, 4.6), dpi=100)
        self.pax = self.pfig.add_subplot(111)
        self.pcanvas = FigureCanvasTkAgg(self.pfig, master=t)
        tbf = tk.Frame(t); tbf.pack(side="bottom", fill="x")
        self.ptb = NavigationToolbar2Tk(self.pcanvas, tbf, pack_toolbar=False); self.ptb.pack(side="left")
        self.pmet = ctk.CTkTextbox(t, height=96, font=("Courier New", 12), wrap="none")
        self.pmet.pack(side="bottom", fill="x", pady=(4, 0))
        self.pcanvas.get_tk_widget().pack(fill="both", expand=True)
        self.pcanvas.mpl_connect("scroll_event", self._pulse_scroll)
        self.pcanvas.mpl_connect("button_press_event", lambda ev: self._pulse_home() if ev.dblclick else None)
        self._pulse_data = None; self._phome = None

    def _pulse_mode_changed(self):
        self.update_pulse()

    def pulse_defaults(self):
        T = 1 / self.design.f_ref
        rise_t = 0.02 * T
        if D._bp(self.design.spec): rise_t = 0.1 / D.fc_of(self.design.spec)         # resolve the carrier of a narrow band
        for k, v in (("amp", "1"), ("width", fl.fmt_si(1.0 * T, "s")), ("rise", fl.fmt_si(rise_t, "s")),
                     ("delay", fl.fmt_si(0.2 * T, "s")), ("span", fl.fmt_si(8 * T, "s"))):
            e = self.p_ent[k]; e.delete(0, "end"); e.insert(0, v.replace(" ", ""))

    def update_pulse(self, keep_view=False):
        if self.design is None: return
        D_ = D
        try:
            g = lambda k: D_.parse_si(self.p_ent[k].get()) if k != "amp" else float(self.p_ent[k].get().replace(",", "."))
            amp, width, rise, delay, span = g("amp"), g("width"), g("rise"), g("delay"), g("span")
            if span <= 0 or width <= 0: raise ValueError("width and span must be positive")
            n = int(np.clip(4 * span / max(rise, 1e-30), 2048, 65536))
            t = np.linspace(0, span, n)
            step = self.p_mode.get() == "Step"
            x = D_.make_input(t, amp, delay, rise, width, step=step)
            y = D_.pulse_response(self.design, t, x, "actual")
            yi = D_.pulse_response(self.design, t, x, "ideal")
            y0 = None
            if self.edited:
                saved = [(c, c.value) for st in self.design.stages for c in st.comps]
                for c, _ in saved: c.value = c.orig
                try: y0 = D_.pulse_response(self.design, t, x, "actual")
                finally:
                    for c, v in saved: c.value = v
            yg = D_.pulse_response(self.design, t, x, "gbw", self.gbw_hz) if self.gbw_hz else None
        except Exception as e:
            self.pmet.configure(state="normal"); self.pmet.delete("1.0", "end"); self.pmet.insert("1.0", f"Error: {e}")
            self.pmet.configure(state="disabled"); traceback.print_exc(); return
        self.pulse_dirty = False
        self._pulse_data = dict(t=t, x=x, y=y, yi=yi, y0=y0, yg=yg, step=step, delay=delay, rise=rise)
        self._pulse_replot(keep_view=keep_view)
        self._pulse_text()

    def _pulse_replot(self, keep_view=False):
        p = self._pulse_data
        if p is None: return
        ax = self.pax
        saved = (ax.get_xlim(), ax.get_ylim()) if (keep_view and self._phome is not None) else None
        ax.clear()
        t = p["t"]; span = t[-1]
        unit, sc = ("ns", 1e9) if span < 1e-6 else (("µs", 1e6) if span < 1e-3 else (("ms", 1e3) if span < 1 else ("s", 1.0)))
        tt = t * sc
        if self.p_in.get(): ax.plot(tt, p["x"], color="#999", lw=1, label="input")
        if self.p_id.get(): ax.plot(tt, p["yi"], "--", color="#555", lw=1, label="ideal")
        if p["y0"] is not None and self.p_or.get(): ax.plot(tt, p["y0"], color="#7aa7e0", lw=1.3, label="as designed")
        ax.plot(tt, p["y"], color="#1f5fbf", lw=1.6, label="edited values" if self.edited else "output (standard values)")
        if p["yg"] is not None and self.p_gb.get(): ax.plot(tt, p["yg"], color="#d9541e", lw=1, label="with op-amp GBW")
        ax.set_xlabel(f"Time [{unit}]"); ax.set_ylabel("Voltage [V]"); ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        self._pscale = sc
        self.pfig.tight_layout()
        self._phome = (ax.get_xlim(), ax.get_ylim())
        if saved is not None: ax.set_xlim(saved[0]); ax.set_ylim(saved[1])
        self.pcanvas.draw_idle()

    def _pulse_text(self):
        p = self._pulse_data
        t, y, yi = p["t"], p["y"], p["yi"]
        def line(tag, yy):
            i, j = int(np.argmax(yy)), int(np.argmin(yy))
            s = f"{tag:<7} max {yy[i]:+.4g} V @ {fl.fmt_si(t[i],'s')}   min {yy[j]:+.4g} V @ {fl.fmt_si(t[j],'s')}"
            if p["step"] and self.design.spec.response == "LPF":
                m = D.step_metrics(t, yy, p["delay"], p["rise"])
                if m:
                    f = lambda v: "n/a" if v is None else fl.fmt_si(v, "s")
                    s += f"\n{'':<7} final {m['final']:+.4g} V  overshoot {m['overshoot']:.2f} %  rise(10-90) {f(m['rise'])}  delay(50%) {f(m['delay'])}  settle(2%) {f(m['settle'])}"
            return s
        txt = line("actual", y) + "\n" + line("ideal", yi)
        if self.design.stages[0].kind == "LADDER":
            txt += "\n(passive: input = source voltage Vs through Rs, output = voltage across the load)"
        self.pmet.configure(state="normal"); self.pmet.delete("1.0", "end"); self.pmet.insert("1.0", txt); self.pmet.configure(state="disabled")

    def _pulse_home(self):
        if self._phome is None: return
        self.pax.set_xlim(self._phome[0]); self.pax.set_ylim(self._phome[1]); self.pcanvas.draw_idle()

    def _pulse_scroll(self, ev):
        if ev.inaxes is None: return
        k = 0.8 if ev.button == "up" else 1.25
        ax = ev.inaxes
        if ev.key and "control" in ev.key:
            lo, hi = ax.get_ylim(); y = ev.ydata; ax.set_ylim(y - (y - lo) * k, y + (hi - y) * k)
        else:
            lo, hi = ax.get_xlim(); x = ev.xdata; ax.set_xlim(x - (x - lo) * k, x + (hi - x) * k)
        self.pcanvas.draw_idle()

    def _on_tab(self):
        cur = self.tabs.get()
        if cur == "Schematic" and self.sch_dirty and self.design is not None:
            self.show_schematics()
        elif cur == "Pulse response" and self.design is not None and (self.pulse_dirty or self._pulse_data is None):
            self.update_pulse()

    def _fv(self, w):                       # freq widget -> Hz
        return float(w.e.get()) * UNITS[w.m.get()]

    def read_spec(self) -> D.Spec:
        sp = D.Spec()
        sp.response = self.resp.get()
        sp.approx = {"Chebyshev II": "chebyshev2"}.get(self.approx.get(), self.approx.get().lower())
        if self.impl.get() == "Digital FIR": sp.approx = "butterworth"
        sp.rs_db = float(self.rs.get())
        sp.implementation = {"Active": "active", "Digital IIR": "digital", "Digital FIR": "fir"}.get(self.impl.get(), "passive")
        if sp.implementation in ("digital", "fir"):
            sp.fs = self._fv(self.dfs); sp.dig_fmt = self.dfmt.get().split()[0]
        if sp.implementation == "fir":
            sp.fir_method = self.FIR_MAP.get(self.approx.get(), "kaiser"); sp.approx = "butterworth"
        sp.f0 = self._fv(self.f0)
        if sp.response in ("BPF", "BSF"): sp.f2 = self._fv(self.f2)
        sp.ripple_db = float(self.ripple.get())
        if sp.implementation == "fir":
            sp.order = None; sp.taps = int(self.order.get()) if self.order_mode.get() == "Manual" else None
            sp.fh = self._fv(self.fh); sp.ah_db = float(self.ah.get())
            if sp.response in ("BPF", "BSF"): sp.fh2 = self._fv(self.fh2)
        elif self.order_mode.get() == "Manual":
            sp.order = int(self.order.get())
        else:
            sp.order = None
            sp.fh = self._fv(self.fh); sp.ah_db = float(self.ah.get())
            if sp.response in ("BPF", "BSF"): sp.fh2 = self._fv(self.fh2)
            sp.a0_db = float(self.a0.get())
        sp.topology = {"Sallen-Key": "SK", "MFB": "MFB", "1-Op-Amp": "TIA", "SV 3-OA": "SV3"}[self.topo.get()]
        sp.notch_impl = {"1 OA twin-T": "TT", "1 OA inv.": "OA1"}.get(self.notch.get(), "SV")
        sp.rz = float(self.rz.get()) * 1e3
        sp.gain_db = float(self.gain.get())
        sp.cap_series, sp.res_series = self.cser.get(), self.rser.get()
        sp.ladder = "pi" if self.ladder.get() == "π" else "T"
        sp.r_ohm = float(self.rsrc.get()); sp.lc_series = self.lcser.get()
        return sp

    def run_design(self):
        try:
            sp = self.read_spec()
            if sp.f0 <= 0: raise ValueError("F0 must be positive")
            d = D.design(sp)
            gbw = self._fv(self.gbw) if sp.implementation == "active" else 0
            self.gbw_hz = gbw if gbw > 0 else None
            v = D.verify(d, self.gbw_hz)
        except Exception as e:
            self.status.configure(text=f"Error: {e}", text_color="#b00020")
            traceback.print_exc()
            return
        self.design, self.verdict, self.verdict0 = d, v, v
        self.edited = False
        self._set_status()
        self.show_components(); self.show_schematics(); self.show_verification(reset=True)
        self.pulse_defaults(); self.pulse_dirty = True; self._pulse_data = None
        self.tabs.set("Verification")
        self.open_comp_window()

    def export_coeffs(self):
        if self.design is None or self.design.digital is None:
            self.status.configure(text="Design a digital filter first", text_color="#b00020"); return
        from tkinter import filedialog
        import digital as DG
        sp = self.design.spec
        fn = filedialog.asksaveasfilename(title="Export coefficients", defaultextension=".txt", initialfile=f"iir_{sp.approx}_{sp.response}.txt",
                                          filetypes=[("Text", "*.txt"), ("All files", "*.*")])
        if not fn: return
        with open(fn, "w", encoding="utf-8") as fh: fh.write(DG.export_text(self.design))
        self.status.configure(text=f"Saved {fn}", text_color="#1b7f3b")

    def _set_status(self):
        v = self.verdict
        extra = "  (edited values)" if self.edited else ""
        self.status.configure(text=(f"Taps = {self.design.order + 1}" if (self.design.digital is not None and self.design.digital.kind == "fir") else f"Order n = {self.design.order}") + f"   |   {'PASS' if v.ok else 'FAIL - see Verification'}{extra}",
                              text_color="#1b7f3b" if v.ok else "#b00020")
        self._cw_status_update()

    # ---- components editor
    def show_components(self):
        d = self.design; sp = d.spec
        L = [(f"Digital {d.digital.kind.upper()} {sp.response}, " + (f"{d.order+1} taps" if d.digital.kind == "fir" else f"order n = {d.order}")) if d.digital is not None
             else f"{sp.approx.capitalize()} {sp.response}, order n = {d.order}",
             (f"Prototype reference bandwidth: {fl.fmt_si(d.f_ref,'Hz')}   centre {fl.fmt_si(D.fc_of(sp),'Hz')}" if D._bp(sp)
              else f"Prototype reference frequency: {fl.fmt_si(d.f_ref,'Hz')}   (-3 dB: {fl.fmt_si(d.f3db,'Hz')})")]
        if sp.implementation == "digital":
            L.append(f"Digital IIR: fs = {fl.fmt_si(sp.fs,'Hz')}, format {self.design.digital.fmt}, {self.design.digital.nsec} biquad section(s)")
        if sp.implementation == "active":
            tn = ("MFB band-pass biquads (1 op-amp each)" if sp.response == "BPF" else "State-variable notch biquads (4 op-amps each)") if D._bp(sp) else ({"TT": "1 op-amp twin-T notch stages (non-inverting, gain K)", "OA1": "1 op-amp inverting-type notch stages"}.get(sp.notch_impl, "State-variable notch stages (4 op-amps)")
                  if sp.approx in ("chebyshev2", "elliptic") else TOPO_NAMES[sp.topology])
            L.append(f"Topology: {tn}   "
                     f"gain: {20*math.log10(d.gain_lin):+.2f} dB   polarity: {'inverting' if d.polarity<0 else 'non-inverting'}")
        L += [f"* {n}" for n in d.notes]
        self.comp_hdr.configure(text="\n".join(l[:52] for l in L))
        inner = self.comp_scroll.inner
        for w in inner.winfo_children(): w.destroy()
        self.comp_vars = {}
        UN = {"ohm": "Ω", "F": "F", "H": "H"}
        fv = lambda x, u: f"{x:.8g}" if u == "coef" else fl.fmt_si(x, UN[u])
        for si, st in enumerate(d.stages):
            tk.Label(inner, text=st.title, font=("Arial", 11, "bold"), anchor="w", bg="#ebebeb").grid(row=0 + 100 * si, column=0, columnspan=6, sticky="w", padx=6, pady=(10, 2))
            for j, h in enumerate(["part", "ideal", "value", "", "", "vs ideal"]):
                tk.Label(inner, text=h, anchor="w", fg="#666", bg="#ebebeb").grid(row=1 + 100 * si, column=j, sticky="w", padx=6)
            for k, c in enumerate(st.comps):
                r = 2 + k + 100 * si
                tk.Label(inner, text=c.name, bg="#ebebeb", width=6, anchor="w").grid(row=r, column=0, padx=6, sticky="w")
                tk.Label(inner, text=fv(c.ideal, c.unit), bg="#ebebeb", width=10, anchor="w").grid(row=r, column=1, padx=6, sticky="w")
                var = tk.StringVar(value=fv(c.value, c.unit))
                e = tk.Entry(inner, textvariable=var, width=11, justify="right")
                e.grid(row=r, column=2, padx=4, pady=1)
                e.bind("<Return>", lambda ev, si=si, c=c, var=var: self._entry_commit(si, c, var))
                e.bind("<FocusOut>", lambda ev, si=si, c=c, var=var: self._entry_commit(si, c, var))
                tk.Button(inner, text="▼", width=1, command=lambda si=si, c=c: self._step(si, c, -1)).grid(row=r, column=3, padx=1)
                tk.Button(inner, text="▲", width=1, command=lambda si=si, c=c: self._step(si, c, +1)).grid(row=r, column=4, padx=1)
                err = tk.Label(inner, text="", bg="#ebebeb", width=10, anchor="w")
                err.grid(row=r, column=5, padx=6, sticky="w")
                self.comp_vars[(si, c.name)] = (var, err, c)
            if st.kind == "DIG_FIR":
                h = st.extra["h_q"]; half = (len(h) + 1) // 2
                txt = tk.Text(inner, width=44, height=min(18, half + 1), font=("Courier New", 9))
                txt.grid(row=2 + 100 * si, column=0, columnspan=6, sticky="w", padx=6, pady=4)
                txt.insert("1.0", "coefficients h[k] (symmetric: h[k] = h[N-1-k]), first half:\n" + "\n".join(f"h[{k:3d}] = {h[k]: .9f}" for k in range(half)))
                txt.configure(state="disabled")
            if st.kind == "LADDER":
                tk.Label(inner, text=f"source R = {st.extra['r_src']:g} Ω, load R = {st.extra['r_load']:.2f} Ω", bg="#ebebeb", anchor="w").grid(
                    row=2 + len(st.comps) + 100 * si, column=0, columnspan=6, sticky="w", padx=6)
        self._refresh_comp_labels()

    def _refresh_comp_labels(self):
        UN = {"ohm": "Ω", "F": "F", "H": "H"}
        for (si, name), (var, err, c) in self.comp_vars.items():
            txt = f"{c.value:.8g}" if c.unit == "coef" else fl.fmt_si(c.value, UN[c.unit])
            if var.get() != txt: var.set(txt)
            e = c.err_pct()
            changed = c.changed()
            err.configure(text=f"{e:+.1f} %", fg="#c0392b" if changed else "#333")

    def _entry_commit(self, si, c, var):
        try:
            v = float(var.get().replace(",", ".")) if c.unit == "coef" else D.parse_si(var.get())
            if c.unit == "coef" and self.design.digital is not None and c.name != "G":
                import digital as DG
                v = DG.quantise(v, self.design.digital.fmt)
        except ValueError:
            var.set(f"{c.value:.8g}" if c.unit == "coef" else fl.fmt_si(c.value, {"ohm": "Ω", "F": "F", "H": "H"}[c.unit])); return
        if abs(v - c.value) <= 1e-9 * abs(c.value):
            self._refresh_comp_labels(); return
        c.value = v
        self._after_edit()

    def _step(self, si, c, direction):
        st = self.design.stages[si]
        c.value = D.step_comp(self.design, st, c, direction)
        self._after_edit()

    def reset_values(self):
        if self.design is None: return
        for st in self.design.stages:
            for c in st.comps: c.value = c.orig
        self._after_edit()

    def _after_edit(self):
        try:
            self.verdict = D.verify(self.design, self.gbw_hz)
        except Exception as e:
            self.status.configure(text=f"Error: {e}", text_color="#b00020"); return
        self.edited = any(c.changed() for st in self.design.stages for c in st.comps)
        self._set_status(); self._refresh_comp_labels()
        self.sch_dirty = True
        self._fill_table()
        self._replot_keep()
        if self.tabs.get() == "Pulse response": self.update_pulse(keep_view=True)
        else: self.pulse_dirty = True

    # ---- schematics
    def show_schematics(self):
        from PIL import ImageTk
        for w in self.sch_frame.winfo_children(): w.destroy()
        self._imgs = []
        for st in self.design.stages:
            tk.Label(self.sch_frame, text=st.title, font=("Arial", 12, "bold"), anchor="w", bg="#ebebeb").pack(fill="x", padx=6, pady=(10, 0))
            try:
                im = Image.open(io.BytesIO(S.png_bytes(st))).convert("RGB")
                scale = min(1.0, 760 / im.width)
                if scale < 1: im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
                ti = ImageTk.PhotoImage(im)
                self._imgs.append(ti)
                tk.Label(self.sch_frame, image=ti, bg="white").pack(anchor="w", padx=6, pady=2)
            except Exception as e:
                tk.Label(self.sch_frame, text=f"(schematic failed: {e})", bg="#ebebeb").pack(anchor="w")
        self.sch_dirty = False
        self.sch_scroll.canvas.yview_moveto(0)

    # ---- verification: table
    def _fill_table(self):
        v = self.verdict
        rows = [f"{'Check':<60}{'Result':<50}Status"] + [f"{a:<60}{b:<50}{c}" for a, b, c in v.rows]
        self.ver_box.configure(state="normal"); self.ver_box.delete("1.0", "end")
        self.ver_box.insert("1.0", "\n".join(rows)); self.ver_box.configure(state="disabled")

    def show_verification(self, reset=False):
        if reset: self.cursors = [None, None]
        self._fill_table()
        self._replot(keep_view=False)

    # ---- verification: plot
    def _curves(self, v):
        from designer import phase_deg, group_delay
        c = {"mag_i": v.ideal_db, "mag_a": v.actual_db, "ph_i": phase_deg(v.ideal_c), "ph_a": phase_deg(v.actual_c),
             "gd_i": group_delay(v.f, v.ideal_c), "gd_a": group_delay(v.f, v.actual_c)}
        if self.design is not None and self.design.digital is not None and self.design.digital.kind == "fir":
            okm = v.ideal_db > v.ideal_db.max() - 50                # group delay is meaningless in the deep stop band
            for k in ("gd_i", "gd_a"): c[k] = np.where(okm, c[k], np.nan)
        if v.actual_gbw_c is not None:
            c["mag_g"] = v.actual_gbw_db; c["ph_g"] = phase_deg(v.actual_gbw_c); c["gd_g"] = group_delay(v.f, v.actual_gbw_c)
        return c

    def _replot_keep(self):
        self._replot(keep_view=True)

    def _replot(self, keep_view=True):
        if self.verdict is None: return
        v, d = self.verdict, self.design
        saved_x = saved_y = None
        if keep_view and self.axes:
            ax0 = next(iter(self.axes.values())); saved_x = ax0.get_xlim()
            saved_y = {k: a.get_ylim() for k, a in self.axes.items()}
        self.fig.clear()
        kinds = ["mag"] + (["ph"] if self.show_ph.get() else []) + (["gd"] if self.show_gd.get() else [])
        axs = self.fig.subplots(len(kinds), 1, sharex=True)
        axs = [axs] if len(kinds) == 1 else list(axs)
        self.axes = dict(zip(kinds, axs))
        c = self._c = self._curves(v)
        c0 = self._curves(self.verdict0) if (self.edited and self.show_orig.get()) else None
        labels = {"mag": "Gain [dB]", "ph": "Phase [deg]", "gd": "Group delay [s]"}
        top = max(v.ideal_db.max(), v.actual_db.max())
        mask = v.ideal_db > top - 60
        for k, ax in self.axes.items():
            if self.show_id.get(): ax.semilogx(v.f, c[k + "_i"], "--", color="#888", label="ideal")
            if c0 is not None: ax.semilogx(v.f, c0[k + "_a"], color="#7aa7e0", lw=1.2, label="as designed")
            ax.semilogx(v.f, c[k + "_a"], color="#1f5fbf", label="edited values" if self.edited else "actual (standard values)")
            if k + "_g" in c: ax.semilogx(v.f, c[k + "_g"], color="#d9541e", lw=1, label="with op-amp GBW")
            if D._bp(d.spec):
                for fx in (d.spec.f0, d.spec.f2): ax.axvline(fx, color="#bbb", lw=0.8)
                for fx in (d.spec.fh, d.spec.fh2):
                    if fx and d.spec.order is None: ax.axvline(fx, color="#c44", lw=0.8, ls=":")
            else:
                ax.axvline(d.f_ref, color="#bbb", lw=0.8)
                if d.spec.fh: ax.axvline(d.spec.fh, color="#c44", lw=0.8, ls=":")
            ax.set_ylabel(labels[k]); ax.grid(True, which="both", alpha=0.3)
        am = self.axes["mag"]; am.set_ylim(top - 80, top + 5)
        am.legend(loc="lower center" if d.spec.response in ("LPF", "BPF") else "lower right", fontsize=8)
        if "gd" in self.axes:
            g = c["gd_a"][mask]; g = g[np.isfinite(g)]
            if len(g) == 0: g = np.array([0.0, 1e-6])
            lo, hi = np.percentile(g, 1), np.percentile(g, 99); pad = max(0.1 * (hi - lo), 0.15 * abs(hi), 1e-12)
            self.axes["gd"].set_ylim(min(lo, 0) - pad, hi + pad)
            self.axes["gd"].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        list(self.axes.values())[-1].set_xlabel("Frequency [Hz]")
        if D._bp(d.spec):
            fcn = D.fc_of(d.spec); bt = (d.spec.f2 - d.spec.f0) / fcn; u = max(2.0, 1 + 4 * bt)
            list(self.axes.values())[0].set_xlim(fcn / u, fcn * u)
        self._home = (next(iter(self.axes.values())).get_xlim(), {k: a.get_ylim() for k, a in self.axes.items()})
        if saved_x is not None:
            next(iter(self.axes.values())).set_xlim(saved_x)
            for k, a in self.axes.items():
                if k in saved_y: a.set_ylim(saved_y[k])
        self.fig.tight_layout()
        # persistent cursor artists
        self._cur_art = []
        colors = ["#0a8a0a", "#b5179e"]
        for n in range(2):
            arts = []
            for k, ax in self.axes.items():
                vl = ax.axvline(v.f[0], color=colors[n], lw=1.2, visible=False)
                mk, = ax.plot([v.f[0]], [0], "o", color=colors[n], ms=5, visible=False)
                arts.append((k, vl, mk))
            self._cur_art.append(arts)
        self._update_cursors()

    # ---- cursors
    def _vals_at(self, fc):
        f = self.verdict.f; lf = np.log(f); x = np.log(fc)
        return {k: float(np.interp(x, lf, self._c[k + "_a"])) for k in ("mag", "ph", "gd")}

    def _update_cursors(self, draw=True):
        if self.verdict is None or not self.axes: return
        info = []
        for n, fc in enumerate(self.cursors):
            if fc is None:
                for k, vl, mk in self._cur_art[n]: vl.set_visible(False); mk.set_visible(False)
                info.append(None); continue
            vals = self._vals_at(fc)
            for k, vl, mk in self._cur_art[n]:
                vl.set_xdata([fc, fc]); vl.set_visible(True)
                mk.set_data([fc], [vals[k]]); mk.set_visible(True)
            info.append((fc, vals["mag"], vals["ph"], vals["gd"]))
        lines = []
        for n, it in enumerate(info):
            if it is None: lines.append(f"C{n+1}: -"); continue
            lines.append(f"C{n+1}: f = {fl.fmt_si(it[0],'Hz'):>10}   gain = {it[1]:8.3f} dB   phase = {it[2]:9.2f} deg   group delay = {fl.fmt_si(it[3],'s')}")
        if info[0] and info[1]:
            a, b = info[0], info[1]
            ratio = b[0] / a[0]
            lines.append(f"Δ: f2/f1 = {ratio:.4g} ({math.log2(ratio):.3f} oct)   Δgain = {b[1]-a[1]:+.3f} dB   Δphase = {b[2]-a[2]:+.2f} deg")
        self.cur_box.configure(state="normal"); self.cur_box.delete("1.0", "end")
        self.cur_box.insert("1.0", "\n".join(lines)); self.cur_box.configure(state="disabled")
        if draw: self.canvas.draw_idle()

    def _clear_cursors(self):
        self.cursors = [None, None]; self._update_cursors()

    def _x_of_pixel(self, px):
        ax = next(iter(self.axes.values()))
        x = ax.transData.inverted().transform((px, 0))[0]
        f = self.verdict.f
        return float(min(max(x, f[0]), f[-1]))

    def _cursor_near(self, ev, tol=8):
        ax = next(iter(self.axes.values()))
        best = None
        for n, fc in enumerate(self.cursors):
            if fc is None: continue
            dx = abs(ax.transData.transform((fc, 0))[0] - ev.x)
            if dx <= tol and (best is None or dx < best[1]): best = (n, dx)
        return None if best is None else best[0]

    # ---- mouse handling
    def _on_press(self, ev):
        if self.verdict is None or not self.axes or ev.inaxes is None: return
        if ev.dblclick: self.reset_view(); return
        mode = self.mode.get()
        if mode == "Cursors":
            n = self._cursor_near(ev)
            if n is None:
                if ev.button == 1: n = 0
                elif ev.button == 3: n = 1
                else: return
                self.cursors[n] = self._x_of_pixel(ev.x)
                self._update_cursors()
            self._drag = ("cursor", n)
        elif mode == "Pan":
            self._drag = ("pan", ev.inaxes, ev.x, ev.y, ev.inaxes.get_xlim(), ev.inaxes.get_ylim())
        else:
            from matplotlib.patches import Rectangle
            rect = Rectangle((ev.xdata, ev.ydata), 0, 0, fill=True, alpha=0.15, color="#1f5fbf", lw=1)
            ev.inaxes.add_patch(rect)
            self._drag = ("zoom", ev.inaxes, ev.xdata, ev.ydata, rect, mode)

    def _on_motion(self, ev):
        dr = self._drag
        if dr is None or self.verdict is None: return
        if dr[0] == "cursor":
            self.cursors[dr[1]] = self._x_of_pixel(ev.x)
            self._update_cursors()
        elif dr[0] == "zoom" and ev.inaxes is dr[1] and ev.xdata is not None:
            _, ax, x0, y0, rect, mode = dr
            if mode == "Zoom X":
                ys, ye = ax.get_ylim(); rect.set_xy((min(x0, ev.xdata), ys)); rect.set_width(abs(ev.xdata - x0)); rect.set_height(ye - ys)
            elif mode == "Zoom Y":
                xs, xe = ax.get_xlim(); rect.set_xy((xs, min(y0, ev.ydata))); rect.set_width(xe - xs); rect.set_height(abs(ev.ydata - y0))
            else:
                rect.set_xy((min(x0, ev.xdata), min(y0, ev.ydata))); rect.set_width(abs(ev.xdata - x0)); rect.set_height(abs(ev.ydata - y0))
            self.canvas.draw_idle()
        elif dr[0] == "pan":
            _, ax, px, py, xl, yl = dr
            inv = ax.transData.inverted()
            a = inv.transform((px, py)); b = inv.transform((ev.x, ev.y))
            # x is logarithmic: shift in log space; y linear
            sh = math.log10(a[0]) - math.log10(max(b[0], 1e-300))
            ax.set_xlim(10 ** (math.log10(xl[0]) + sh), 10 ** (math.log10(xl[1]) + sh))
            dy = a[1] - b[1]
            ax.set_ylim(yl[0] + dy, yl[1] + dy)
            self.canvas.draw_idle()

    def _on_release(self, ev):
        dr, self._drag = self._drag, None
        if dr is None: return
        if dr[0] == "zoom":
            _, ax, x0, y0, rect, mode = dr
            rect.remove()
            if ev.inaxes is ax and ev.xdata is not None:
                if mode in ("Zoom X", "Zoom XY") and abs(math.log(ev.xdata / x0)) > 0.01:
                    ax.set_xlim(min(x0, ev.xdata), max(x0, ev.xdata))
                if mode in ("Zoom Y", "Zoom XY") and abs(ev.ydata - y0) > 1e-12 * max(1, abs(y0)):
                    ax.set_ylim(min(y0, ev.ydata), max(y0, ev.ydata))
            self.canvas.draw_idle()

    def _on_scroll(self, ev):
        if ev.inaxes is None or not self.axes: return
        k = 0.8 if ev.button == "up" else 1.25              # <1 zoom in
        ax = ev.inaxes
        if ev.key and "control" in ev.key:                  # Y of the axes under the mouse
            lo, hi = ax.get_ylim(); y = ev.ydata
            ax.set_ylim(y - (y - lo) * k, y + (hi - y) * k)
        else:                                               # X (shared), log scale around the mouse
            lo, hi = ax.get_xlim(); x = math.log10(ev.xdata)
            ax.set_xlim(10 ** (x - (x - math.log10(lo)) * k), 10 ** (x + (math.log10(hi) - x) * k))
        self.canvas.draw_idle()

    def reset_view(self):
        if not self.axes or not getattr(self, "_home", None): return
        xl, yl = self._home
        next(iter(self.axes.values())).set_xlim(xl)
        for k, a in self.axes.items(): a.set_ylim(yl[k])
        self.canvas.draw_idle()

    def auto_y(self):
        """rescale every Y axis to the curves inside the current X range."""
        if not self.axes: return
        f = self.verdict.f
        xl = next(iter(self.axes.values())).get_xlim()
        m = (f >= xl[0]) & (f <= xl[1])
        if m.sum() < 2: return
        for k, ax in self.axes.items():
            arrs = [self._c[k + "_a"][m]] + ([self._c[k + "_i"][m]] if self.show_id.get() else [])
            if k + "_g" in self._c: arrs.append(self._c[k + "_g"][m])
            lo = min(a.min() for a in arrs); hi = max(a.max() for a in arrs)
            pad = 0.06 * (hi - lo) if hi > lo else 1.0
            ax.set_ylim(lo - pad, hi + pad)
        self.canvas.draw_idle()


if __name__ == "__main__":
    App().mainloop()
