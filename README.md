# Zolver 🧩

Automatischer Puzzle-Löser mit Computer Vision und Pattern-Matching.

<p align="center">
<img src="resources/samples/van-gogh.png" width="600">
</p>

## Quick Start

```bash
pip install -r requirements.txt
python3 app.py
```

Öffne `http://localhost:8080` und lade dein Puzzle-Bild hoch.

## Funktionsweise

1. **Preprocessing** - Binärschwellwert, morphologische Operationen, Konturerkennung
2. **Kantenerkennung** - Relative Winkel zwischen Punkten analysieren, Kanten klassifizieren
3. **Matching** - Länge, Farbe und Form der Kanten vergleichen
4. **Lösen** - Rahmen zuerst, dann von außen nach innen füllen

## API

- `POST /api/upload` - Puzzle hochladen
- `GET /api/status/:id` - Status abrufen
- `GET /api/robot-json/:id` - Robot-Anweisungen als JSON
- `GET /results/:id/:file` - Ergebnisse herunterladen

## Tech Stack

Python 3.9+ • Flask • OpenCV • NumPy • SciPy • Numba

---

**Zolver** © 2025
