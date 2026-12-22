# Filter Designer

Python app (CustomTkinter + matplotlib + schemdraw) for active, passive and digital filters, plus microstrip PCB filters (1-50 GHz).

## Install
Tested with Python 3.14 on Windows.

    pip install -r requirements.txt
    python filter_app.py

## Features
- Active / passive filters: Butterworth, Chebyshev, Bessel, Chebyshev II, elliptic; LPF, HPF, BPF, BSF; component values from E-series.
- Digital IIR / FIR filters.
- PCB filters (microstrip): stepped-impedance LPF, parallel-coupled BPF, interdigital BPF (with shorting vias).
- KiCad `.kicad_pcb` export (with port pads and vias) and openEMS export / calibration.

## Interdigital BPF note
The via inductance in the model is scaled to match the EMS Sim / openEMS box via (`pcb_interdigital.VIA_L_SCALE = 0.11`).
For a real board with a real via set it to 1.0 and calibrate against EM.

See `NOTES.txt` for the detailed history of each version.
