# Jetson field deployment

The nested ARM64 runtime is complete and checksum-pinned. Use a station user and the CPython 3.12 interpreter matching the board's preprovisioned CUDA or TensorRT ONNX Runtime and OpenCV. Board preflight reads the board model and L4T release, lists video nodes and OpenCV capture backends, and executes a known convolution. It verifies GPU operator placement and numeric output.

```sh
python3.12 install-board.py
python3.12 install-board.py --install
systemctl --user daemon-reload
systemctl --user enable --now reefvision-edge
systemctl --user status reefvision-edge
journalctl --user -u reefvision-edge -b
```

To start before an interactive login, arrange user lingering on the field system under its administrator's policy. For local viewing, connect a browser to localhost on port 8765. For a laptop or phone, use an authenticated local SSH tunnel to the loopback listener. A phone with USB-C generally needs a compatible video-capture device and application to view an HDMI signal. The field service runs with the display disconnected.

Create a named project and register the real model and camera. In Station and deployment, select the project, enable the controller, select **Start the selected project when the service starts**, and save. Model, cameras, observation cadence, file destinations and minimum free space are part of the named project. Keep a configured physical switch in its safe initial state before starting the service. The generic ARM64 guide inside the nested runtime includes active-level wiring, rollback, camera and hardware acceptance steps.

Save the on-board preflight JSON and systemd journal, and exercise an actual chosen USB, CSI or network camera with the intended model. Read back raw/annotated segments and the scientific workbook. Commission the exact carrier, powered GPIO interface and wiring before enabling the optional MCP23017 profile. The Windows CUDA binaries and TensorRT engine files for a different architecture are unsuitable for this board.

Physical Jetson, camera, wiring and power-cut acceptance must be recorded for the target station.
