# wifisense

Camera free presence, motion and breathing detection using WiFi Channel State Information (CSI).

WiFi signals bounce off people in a room. When someone walks, or even just breathes, the way the signal travels changes a little, and that shows up in the CSI that some WiFi chips (like the ESP32 S3) can report. This project turns those small changes into useful information, built from scratch.

## Status

| Phase | What | Status |
|---|---|---|
| 1 | Project setup, CSI data model, physics based simulator, CLI | done |
| 2 | Signal processing: phase cleaning, filtering, presence and motion detection | planned |
| 3 | Breathing rate estimation | planned |
| 4 | Live web dashboard (FastAPI + WebSocket) | planned |
| 5 | ESP32 S3 firmware and real CSI capture | planned |
| 6 | Room calibration, multiple nodes, small ML model | planned |

## Quick start

```bash
pip install -e ".[dev]"
pytest

wifisense simulate --scenario enter_and_sit --duration 90 --seed 7 --out data/enter.npz
wifisense info data/enter.npz
wifisense plot data/enter.npz
```

Scenarios: `empty`, `walking`, `breathing`, `enter_and_sit`.

## How the simulator works

Each subcarrier sees the sum of several signal paths: static ones from walls and furniture, and one that reflects off a person. Walking changes the length of that path by metres, breathing changes it by about a centimetre. The simulator also adds the errors real WiFi chips make (random phase offset per frame, phase slope across subcarriers, gain jumps), so the signal processing in phase 2 has to handle the same problems real data has.

![enter and sit](docs/enter_and_sit.png)

## Privacy

Breathing and movement data about people is personal data. Only use this in your own home, or where everyone in the room knows about it and agrees.
