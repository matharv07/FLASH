# Alternate Variant — `flash_highspeed` (6.5 m/s High-Speed Envelope)

This is our Stage 9c (`9e` in report numbering) high-speed policy checkpoint **prior** to Stage 9d (low-speed habit removal) and Stage 9e (wheel-cap `32.5–35.5 rad/s` robustness + command shaper).

| Policy | Envelope (`lin_vel_x`) | Key Additions | SHA256 |
|---|---:|---|---|
| **Main [`../../final.pt`](../../final.pt) (`FLASH`)** | `[-2.0, 5.8] m/s` | Habit removal + `32.5–35.5 rad/s` wheel-cap DR + stateless command shaper + `1.5 m/s` ACS & rev guard | `e6ded0ad...19def` |
| **Variant `flash_highspeed` (this folder)** | `[-2.0, 6.5] m/s` | Unshaped `6.5 m/s` sprint ceiling + `1.5 m/s` ACS & rev guard | `eda880b7...75f21` |

Use `policy/final.pt` for hardware-realistic deployment; use `policy/variants/flash_highspeed/final.pt` to compare unshaped high-speed behavior under ideal/v3.1 motor specs.
