"""pcb_gui.py - window for the distributed microstrip PCB filters (stepped-impedance LPF, parallel-coupled BPF).
Opened from the main Filter Designer ("Microstrip PCB filters...") or run directly:  python pcb_gui.py
"""
from __future__ import annotations
import os
import math
import csv, math, queue, threading, traceback
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pcb as P

GHZ = 1e9


class PcbWindow(ctk.CTkToplevel):
    def __init__(self, master=None):
        super().__init__(master)
        self.title("Microstrip PCB filters  (1 - 50 GHz)")
        self.geometry("1380x860")
        self.design = None
        self._busy = False
        left = ctk.CTkScrollableFrame(self, width=330)
        left.pack(side="left", fill="y", padx=6, pady=6)
        left.grid_columnconfigure(1, weight=1)
        self._r = 0
        self._lbl = {}

        def sec(txt):
            ctk.CTkLabel(left, text=txt, font=ctk.CTkFont(size=15, weight="bold")).grid(row=self._r, column=0, columnspan=2, sticky="w", padx=10, pady=(12, 2)); self._r += 1

        def row(label, factory):
            lb = ctk.CTkLabel(left, text=label, anchor="w"); lb.grid(row=self._r, column=0, sticky="w", padx=(10, 4), pady=3)
            w = factory(left); w.grid(row=self._r, column=1, sticky="ew", padx=(0, 10), pady=3)
            self._lbl[id(w)] = lb; self._r += 1
            return w

        def ent(default):
            def f(p):
                e = ctk.CTkEntry(p); e.insert(0, str(default)); return e
            return f

        sec("1  Filter")
        self.kind = row("Type", lambda p: ctk.CTkOptionMenu(p, values=["LPF  stepped-Z", "BPF  coupled-line", "BPF  interdigital"], command=lambda _: self._refresh()))
        self.kind.set("BPF  coupled-line")
        self.approx = row("Approximation", lambda p: ctk.CTkOptionMenu(p, values=["Chebyshev", "Butterworth"], command=lambda _: self._refresh()))
        self.n = row("Order n", lambda p: ctk.CTkOptionMenu(p, values=[str(i) for i in range(2, 10)]))
        self.n.set("3")
        self.ripple = row("Ripple [dB]", ent(0.1))
        self.fc = row("Cut-off fc [GHz]", ent(5))
        self.f1 = row("Lower edge F1 [GHz]", ent(9.5))
        self.f2 = row("Upper edge F2 [GHz]", ent(10.5))
        self.zl = row("Low Z (shunt C) [Ω]", ent(20))
        self.zh = row("High Z (series L) [Ω]", ent(110))
        self.z0 = row("System Z0 [Ω]", ent(50))

        sec("2  Substrate")
        self.sub = row("Material", lambda p: ctk.CTkOptionMenu(p, values=list(P.LIBRARY) + ["Custom"], command=lambda _: self._sub_changed()))
        self.sub.set("RO4350B")
        self.h = row("Thickness h [mm]", lambda p: ctk.CTkComboBox(p, values=[]))
        self.er = row("Dk (εr)", ent(3.66))
        self.td = row("Loss tangent", ent(0.0037))
        self.cu = row("Copper [µm]", ent(35))
        self.rough = row("Roughness Rq [µm]", ent(0))
        self.note = ctk.CTkLabel(left, text="", wraplength=290, justify="left", anchor="w", text_color="gray40")
        self.note.grid(row=self._r, column=0, columnspan=2, sticky="w", padx=10); self._r += 1

        sec("3  Manufacturing limits")
        self.wmin = row("Min trace [mm]", ent(0.1))
        self.smin = row("Min gap [mm]", ent(0.1))
        self.tune = row("Tune on full model", lambda p: ctk.CTkSwitch(p, text=""))
        self.tune.select()

        sec("4  openEMS correction (BPF)")
        self.em_l = row("Length factor", ent(1.0))
        self.em_k = row("Coupling factor", ent(1.0))

        self.btn = ctk.CTkButton(left, text="Design", height=38, command=self.run)
        self.btn.grid(row=self._r, column=0, columnspan=2, sticky="ew", padx=10, pady=(14, 4)); self._r += 1
        self.status = ctk.CTkLabel(left, text="", wraplength=300, justify="left", anchor="w"); self.status.grid(row=self._r, column=0, columnspan=2, sticky="w", padx=10); self._r += 1
        ctk.CTkButton(left, text="Export table + layout (CSV)", command=self.export_csv).grid(row=self._r, column=0, columnspan=2, sticky="ew", padx=10, pady=(8, 2)); self._r += 1
        ctk.CTkButton(left, text="Export openEMS script (validation) ...", fg_color="#6a3fa0", command=self.export_ems).grid(row=self._r, column=0, columnspan=2, sticky="ew", padx=10, pady=(2, 2)); self._r += 1
        ctk.CTkButton(left, text="Export KiCad PCB (.kicad_pcb) ...", fg_color="#6a3fa0", command=self.export_kicad).grid(row=self._r, column=0, columnspan=2, sticky="ew", padx=10, pady=(2, 2)); self._r += 1
        ctk.CTkButton(left, text="Apply empirical factors (openEMS study)", fg_color="#6a3fa0", command=self.auto_factors).grid(row=self._r, column=0, columnspan=2, sticky="ew", padx=10, pady=(2, 2)); self._r += 1
        ctk.CTkButton(left, text="Calibrate from openEMS result (csv) ...", fg_color="#6a3fa0", command=self.calibrate).grid(row=self._r, column=0, columnspan=2, sticky="ew", padx=10, pady=(2, 2)); self._r += 1

        tabs = ctk.CTkTabview(self); tabs.pack(side="left", fill="both", expand=True, padx=(0, 6), pady=6)
        self.tabs = tabs
        for nm in ("Layout", "Response", "Table"): tabs.add(nm)
        self.lfig = Figure(figsize=(8, 4), dpi=100); self.lax = self.lfig.add_subplot(111)
        self.lcv = FigureCanvasTkAgg(self.lfig, master=tabs.tab("Layout")); self.lcv.get_tk_widget().pack(fill="both", expand=True)
        rt = tabs.tab("Response")
        bar = ctk.CTkFrame(rt); bar.pack(fill="x")
        ctk.CTkLabel(bar, text="f min [GHz]").pack(side="left", padx=4)
        self.fmin = ctk.CTkEntry(bar, width=70); self.fmin.pack(side="left"); self.fmin.insert(0, "")
        ctk.CTkLabel(bar, text="f max [GHz]").pack(side="left", padx=4)
        self.fmax = ctk.CTkEntry(bar, width=70); self.fmax.pack(side="left"); self.fmax.insert(0, "")
        ctk.CTkButton(bar, text="Update", width=80, command=self.plot_response).pack(side="left", padx=8)
        self.ideal = ctk.CTkCheckBox(bar, text="ideal lumped", command=self.plot_response); self.ideal.select(); self.ideal.pack(side="left", padx=8)
        self.rfig = Figure(figsize=(8, 5), dpi=100); self.rax = self.rfig.add_subplot(111)
        self.rcv = FigureCanvasTkAgg(self.rfig, master=rt); self.rcv.get_tk_widget().pack(fill="both", expand=True)
        self.txt = ctk.CTkTextbox(tabs.tab("Table"), font=ctk.CTkFont(family="Courier New", size=12)); self.txt.pack(fill="both", expand=True)
        self._sub_changed(); self._refresh()

    # ---------------------------------------------------------------------------------------------- helpers
    def _show(self, w, on):
        lb = self._lbl[id(w)]
        if on: w.grid(); lb.grid()
        else: w.grid_remove(); lb.grid_remove()

    def _refresh(self):
        lpf = self.kind.get().startswith("LPF")
        for w, on in ((self.fc, lpf), (self.zl, lpf), (self.zh, lpf), (self.f1, not lpf), (self.f2, not lpf)): self._show(w, on)
        self._show(self.ripple, self.approx.get() == "Chebyshev")

    def _sub_changed(self):
        nm = self.sub.get()
        if nm == "Custom":
            self.h.configure(values=["0.254", "0.508", "0.8", "1.0", "1.6"]); self.note.configure(text="Custom substrate: enter Dk, loss tangent and thickness.")
            return
        er, td, hs, note = P.LIBRARY[nm]
        self.h.configure(values=[f"{x:g}" for x in hs]); self.h.set(f"{hs[len(hs)//2]:g}")
        self.er.delete(0, "end"); self.er.insert(0, f"{er:g}"); self.td.delete(0, "end"); self.td.insert(0, f"{td:g}")
        self.note.configure(text=note + ".  Values are typical, not guaranteed: check the datasheet for your stack-up.")

    def _f(self, w, name):
        try: return float(str(w.get()).replace(",", "."))
        except ValueError: raise ValueError(f"{name}: not a number")

    def _read(self):
        sub = P.Substrate(self.sub.get(), self._f(self.er, "Dk"), self._f(self.td, "loss tangent"), self._f(self.h, "thickness") * 1e-3,
                          self._f(self.cu, "copper") * 1e-6, self._f(self.rough, "roughness") * 1e-6)
        if sub.er <= 1 or sub.h <= 0: raise ValueError("Dk must be > 1 and thickness > 0")
        p = dict(sub=sub, approx=self.approx.get().lower(), n=int(self.n.get()), ripple=self._f(self.ripple, "ripple") if self.approx.get() == "Chebyshev" else 0.0,
                 z0=self._f(self.z0, "Z0"), wmin=self._f(self.wmin, "min trace") * 1e-3, smin=self._f(self.smin, "min gap") * 1e-3, tune=bool(self.tune.get()))
        if self.kind.get().startswith("LPF"):
            p.update(kind="lpf", fc=self._f(self.fc, "fc") * GHZ, zl=self._f(self.zl, "Zl"), zh=self._f(self.zh, "Zh"))
            if not (0.1e9 <= p["fc"] <= 60e9): raise ValueError("fc must be in the 0.1 - 60 GHz range")
        else:
            p.update(kind="bpf", id=self.kind.get().endswith("interdigital"), f1=self._f(self.f1, "F1") * GHZ, f2=self._f(self.f2, "F2") * GHZ,
                     em_l=self._f(self.em_l, "length factor"), em_k=self._f(self.em_k, "coupling factor"))
            if not (0.5 <= p["em_l"] <= 1.5 and 0.2 <= p["em_k"] <= 3.0): raise ValueError("correction factors out of range")
            if not (0 < p["f1"] < p["f2"]): raise ValueError("need 0 < F1 < F2")
        return p

    # ---------------------------------------------------------------------------------------------- design
    def run(self):
        if self._busy: return
        try: p = self._read()
        except Exception as e:
            self.status.configure(text=f"Error: {e}", text_color="#b00020"); return
        self._busy = True; self.btn.configure(state="disabled", text="Designing ..."); self.status.configure(text="working (field solver + tuning, may take ~10 s) ...", text_color="gray30")

        self._q = queue.Queue()

        def work():
            try:
                if p["kind"] == "lpf":
                    d = P.design_lpf_si(p["sub"], p["fc"], p["approx"], p["n"], p["ripple"], p["zl"], p["zh"], p["z0"], p["tune"], p["wmin"])
                else:
                    if p["id"]:
                        import pcb_interdigital as ID
                        d = ID.design_bpf_id(p["sub"], p["f1"], p["f2"], p["approx"], p["n"], p["ripple"], p["z0"], p["tune"])
                    else:
                        d = P.design_bpf_pc(p["sub"], p["f1"], p["f2"], p["approx"], p["n"], p["ripple"], p["z0"], p["tune"])
                    if abs(p["em_l"] - 1) > 1e-9 or abs(p["em_k"] - 1) > 1e-9: P.apply_em_correction(d, p["em_l"], p["em_k"])
                res = (d, P.check_design(d, p["wmin"], p["smin"]), None)
            except Exception as e:
                res = (None, [], f"{e}")
                traceback.print_exc()
            self._q.put(res)
        threading.Thread(target=work, daemon=True).start()
        self.after(150, self._poll)

    def _poll(self):
        try: res = self._q.get_nowait()
        except queue.Empty:
            self.after(150, self._poll); return
        self._done(res)

    def _done(self, res):
        self._busy = False; self.btn.configure(state="normal", text="Design")
        d, warns, err = res
        if err:
            self.status.configure(text=f"Error: {err}", text_color="#b00020"); return
        self.design = d; self.warns = warns
        self.status.configure(text="Done" + (f"  -  {len(warns)} warning(s), see Table" if warns else "  -  no warnings"), text_color="#b26a00" if warns else "#1b7f3b")
        self.fmin.delete(0, "end"); self.fmax.delete(0, "end")
        self.plot_layout(); self.plot_response(); self.fill_table()

    # ---------------------------------------------------------------------------------------------- output
    def plot_layout(self):
        self.lfig.clear(); ax = self.lfig.add_subplot(111); P.plot_layout(self.design, ax)
        ax.set_title(f"{self.design.kind}  -  {self.design.sub.name}, h = {self.design.sub.h*1e3:g} mm  (top copper, mm)")
        self.lfig.tight_layout(); self.lcv.draw()

    def _range(self):
        d = self.design
        if d.kind == "LPF-SI": lo, hi = 0.05 * d.f_edges[0], 4 * d.f_edges[0]
        else: lo, hi = 0.5 * d.info["f0"], 1.6 * d.info["f0"]
        try:
            if self.fmin.get().strip(): lo = float(self.fmin.get()) * GHZ
            if self.fmax.get().strip(): hi = float(self.fmax.get()) * GHZ
        except ValueError: pass
        return lo, hi

    def plot_response(self):
        d = self.design
        if d is None: return
        lo, hi = self._range()
        if not (0 < lo < hi): return
        f = np.linspace(lo, hi, 900)
        s11, s21 = d.s21(f)
        self.rfig.clear(); ax = self.rfig.add_subplot(111)
        if self.ideal.get():
            g = d.info["g"]
            if d.kind == "LPF-SI": ide = P._ladder_ideal_db(g[:d.info["n"]], 1, f, d.f_edges[0], d.z0)
            else:
                f0 = d.info["f0"]; x = np.abs(f / f0 - f0 / f) / d.info["fbw"]; ide = P._ladder_ideal_db(g[:d.info["n"]], 1, x, 1.0, d.z0)
            ax.plot(f / GHZ, ide, "k--", lw=1, label="ideal lumped S21")
        ax.plot(f / GHZ, 20 * np.log10(np.abs(s21) + 1e-12), lw=1.8, label="S21 (model)")
        ax.plot(f / GHZ, 20 * np.log10(np.abs(s11) + 1e-12), lw=1.4, label="S11 (model)")
        ax.set_ylim(-70, 3); ax.set_xlabel("GHz"); ax.set_ylabel("dB"); ax.grid(alpha=0.3); ax.legend(loc="lower right")
        a21 = 20 * np.log10(np.abs(s21) + 1e-12); k = int(np.argmax(a21))
        ax.set_title(f"min insertion loss {-a21[k]:.2f} dB @ {f[k]/GHZ:.3f} GHz  (quasi-static model + dispersion; no junction effects)")
        self.rfig.tight_layout(); self.rcv.draw()

    def fill_table(self):
        d = self.design; L = []
        L.append(f"{d.kind}   substrate {d.sub.label()}")
        if d.kind == "LPF-SI":
            L.append(f"fc = {d.f_edges[0]/GHZ:g} GHz   order {d.info['n']}   {d.info['approx']}   Zl = {d.info['zl']:g}  Zh = {d.info['zh']:.1f} ohm   (50 ohm width {d.info['w50']*1e3:.3f} mm)")
            L.append(f"{'section':8s}{'role':14s}{'Z [ohm]':>9s}{'width mm':>10s}{'length mm':>11s}")
            for s in d.sections: L.append(f"{s.name:8s}{('shunt C (low Z)' if s.name[0]=='C' else 'series L (high Z)'):14s}{s.z0:9.1f}{s.w*1e3:10.3f}{s.l*1e3:11.3f}")
            L.append(f"total length {sum(s.l for s in d.sections)*1e3:.2f} mm  (+ 50 ohm feeds)")
        elif d.kind == "BPF-ID":
            par = d.info["par"]
            L.append(f"{d.f_edges[0]/GHZ:g} - {d.f_edges[1]/GHZ:g} GHz   centre {d.info['f0']/GHZ:.3f} GHz   order {d.info['n']}   {d.info['approx']}   FBW {d.info['fbw']*100:.1f} %   (50 ohm feed width {d.info['w50']*1e3:.3f} mm)")
            L.append(f"interdigital: {par['n']} resonators, width {par['w']*1e3:.3f} mm, length (via centre to open end) {par['Lm']*1e3:.3f} mm;  tuning: length x {d.info['length_scale']:.4f}, coupling x {d.info['kappa']:.3f}, tap x {d.info['qfac']:.3f}")
            L.append(f"shorting vias (F.Cu -> B.Cu): drill {par['via_drill']:.2f} mm, pad {par['via_pad']:.2f} mm;  tap height from the shorted end: in {par['t_in']*1e3:.3f} mm, out {par['t_out']*1e3:.3f} mm")
            L.append(f"{'gap':8s}{'gap mm':>9s}")
            for s in d.sections: L.append(f"{s.name:8s}{s.s*1e3:9.3f}")
            L.append("adjacent resonators are short-circuited at opposite ends; the via inductance shifts the band strongly (about 6 % per 0.07 nH):")
            L.append("calibrate the length factor with an EM simulation (via model, mesh and via size matter).")
        else:
            L.append(f"{d.f_edges[0]/GHZ:g} - {d.f_edges[1]/GHZ:g} GHz   centre {d.info['f0']/GHZ:.3f} GHz   order {d.info['n']}   {d.info['approx']}   FBW {d.info['fbw']*100:.1f} %   (50 ohm width {d.info['w50']*1e3:.3f} mm)")
            L.append(f"tuning: length scale {d.info['length_scale']:.4f}, coupling x {d.info['kappa']:.3f}")
            L.append(f"{'section':8s}{'Z0e':>8s}{'Z0o':>8s}{'width mm':>10s}{'gap mm':>9s}{'length mm':>11s}{'open-end mm':>13s}")
            for s in d.sections: L.append(f"{s.name:8s}{s.z0e:8.1f}{s.z0o:8.1f}{s.w*1e3:10.3f}{s.s*1e3:9.3f}{s.l*1e3:11.3f}{s.ext*1e3:13.3f}")
            L.append("strip k couples to strip k-1 (section k) and strip k+1 (section k+1); the quoted length is the physical coupled length;")
            L.append("each resonator is two consecutive sections (about lambda/2).  Add the 50 ohm feed lines at the first / last strip.")
        L.append("")
        if d.notes: L += ["Notes:"] + [" * " + n for n in d.notes]
        L += ["", "Warnings:" if self.warns else "No manufacturability warnings."] + [" ! " + w for w in self.warns]
        L += ["", "Model limits: quasi-static field solution + Kobayashi dispersion; no step / T-junction / bend / radiation / port effects.",
              "Confirm with an EM simulation (openEMS) before manufacturing, especially above ~10 GHz."]
        self.txt.delete("1.0", "end"); self.txt.insert("1.0", "\n".join(L))

    def auto_factors(self):
        try:
            f1 = self._f(self.f1, "F1") * GHZ; f2 = self._f(self.f2, "F2") * GHZ
            fl, fk = P.em_default_factors((f2 - f1) / math.sqrt(f1 * f2), int(self.n.get()))
        except Exception as e:
            self.status.configure(text=f"Error: {e}", text_color="#b00020"); return
        self.em_l.delete(0, "end"); self.em_l.insert(0, f"{fl:.4f}")
        self.em_k.delete(0, "end"); self.em_k.insert(0, f"{fk:.4f}")
        self.run()

    def calibrate(self):
        """fit an effective length / coupling to an openEMS result of the CURRENT design and update the correction factors"""
        if self.design is None or self.design.kind != "BPF-PC":
            messagebox.showinfo("Calibrate", "Design a parallel-coupled BPF first (the CSV must belong to this design)."); return
        fn = filedialog.askopenfilename(filetypes=[("openEMS result", "*_result.csv"), ("CSV", "*.csv")])
        if not fn or self._busy: return
        d = self.design
        self.status.configure(text="fitting the openEMS result ...", text_color="gray30"); self.update_idletasks()
        try:
            import pcb_calib as C
            fl, fk, cost = C.corrected_factors(d, fn)
        except Exception as e:
            self.status.configure(text=f"Calibration error: {e}", text_color="#b00020"); return
        self.em_l.delete(0, "end"); self.em_l.insert(0, f"{fl:.4f}")
        self.em_k.delete(0, "end"); self.em_k.insert(0, f"{fk:.4f}")
        self.status.configure(text=f"fit rms {math.sqrt(cost):.1f} dB;  length x {fl:.4f}, coupling x {fk:.4f}  -> redesigning ...", text_color="#1b7f3b")
        self.run()

    def export_kicad(self):
        if self.design is None:
            messagebox.showinfo("Export", "Design first"); return
        import pcb_kicad as K
        fn = filedialog.asksaveasfilename(defaultextension=".kicad_pcb", filetypes=[("KiCad PCB", "*.kicad_pcb")], initialfile=f"{self.design.kind.replace('-', '_').lower()}.kicad_pcb")
        if not fn: return
        try:
            r = K.write_kicad_pcb(self.design, fn)
        except Exception as e:
            messagebox.showerror("KiCad export", str(e)); return
        self.status.configure(text=f"Saved {os.path.basename(fn)}  (board {r['board_mm'][0]:.1f} x {r['board_mm'][1]:.1f} mm)", text_color="#1b7f3b")

    def export_ems(self):
        if self.design is None:
            messagebox.showinfo("Export", "Design first"); return
        import pcb_openems as E
        fn = filedialog.asksaveasfilename(defaultextension=".py", filetypes=[("Python", "*.py")], initialfile=f"ems_{self.design.kind.replace('-', '_').lower()}.py")
        if not fn: return
        try:
            cfg = E.write_openems_script(self.design, fn)
        except Exception as e:
            messagebox.showerror("openEMS export", str(e)); return
        self.status.configure(text=f"Saved {os.path.basename(fn)} (+ _model.csv); ~{cfg['cells_estimate']/1e6:.1f} Mcells", text_color="#1b7f3b")

    def export_csv(self):
        if self.design is None:
            messagebox.showinfo("Export", "Design first"); return
        fn = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")], initialfile=f"pcb_{self.design.kind}.csv")
        if not fn: return
        d = self.design
        with open(fn, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["# " + d.sub.label()]); w.writerow(["# sections (mm)"])
            w.writerow(["name", "width_mm", "gap_mm", "length_mm", "Z0e_ohm", "Z0o_ohm", "Z_ohm"])
            for s in d.sections: w.writerow([s.name, f"{s.w*1e3:.4f}", f"{s.s*1e3:.4f}", f"{s.l*1e3:.4f}", f"{s.z0e:.2f}", f"{s.z0o:.2f}", f"{s.z0:.2f}"])
            w.writerow([]); w.writerow(["# copper rectangles (mm)"]); w.writerow(["name", "x0", "y0", "x1", "y1"])
            for r in P.layout_rects(d): w.writerow([r[0]] + [f"{v:.4f}" for v in r[1:]])
        self.status.configure(text=f"Saved {fn}", text_color="#1b7f3b")


if __name__ == "__main__":
    ctk.set_appearance_mode("light")
    root = ctk.CTk(); root.withdraw()
    w = PcbWindow(root); w.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
