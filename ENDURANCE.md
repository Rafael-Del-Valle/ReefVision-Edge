# ReefVision Edge 1.1.8 · CPU endurance

The portable CPU station completed 24 hours (86,400 seconds). All 172,780 scheduled observations were numeric, with zero missing observations and zero uncertain timestamps. Verification covered 2,610,404 decoded video frames and 10,078 clips. Offline registered installation and upgrade and shorter CPU and CUDA controls also passed. The full day applies only to that controlled portable CPU configuration.

| Measure | Result |
|---|---:|
| Acquisition | 86,400 seconds |
| Numeric observations | 172,780 of 172,780 |
| Valid zero readings | 86,390 |
| Missing readings | 0 |
| Uncertain timestamps | 0 |
| Decoded video frames | 2,610,404 |
| Verified clips | 10,078 |

The two controlled streams each contributed 86,390 observations. The schedule excluded the planned pause. Decoded presentations include held frames. Each observation represents a scheduled reading, independent of the video frame count. Process memory rose between the first and last hour and warrants monitoring on longer sessions.

A short MSI CUDA run recorded 38 raw inputs. The inference queue dropped the first three before publication. All 35 published results matched the database and workbook. Preview overlays can lag. Allow a warm-up interval and inspect timing and dropped-frame diagnostics before interpreting a short sample. A missing prediction cannot be counted as zero organisms. A controlled endurance result does not establish field accuracy, uninterrupted GPU inference or support for every camera.
