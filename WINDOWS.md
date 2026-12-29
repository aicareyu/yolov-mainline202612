# Running on Windows

Double-click `start_windows.bat`, then open http://localhost:5000.

The start file sets these unless the environment or `.env` already does:

| Setting | Value | Why |
| --- | --- | --- |
| `RETENTION_DAYS` | 3650 | At every start the application permanently deletes uploads and records that are older. Its own default is 90. |
| `AIE_HOST` | 127.0.0.1 | Only this computer can open it. Use `0.0.0.0` for the network. |
| `AIE_DEBUG` | 0 | Debug mode must not be reachable from a network. |

Starting `python app.py` directly skips these and uses the application's own defaults.

## Install again

Needs Python 3.10, an NVIDIA driver, and two Microsoft Visual C++ runtimes (x64): 2015-2022 for PyTorch,
and 2013 for the barcode reader `pyzbar`. In PowerShell, in this folder:

```powershell
python -m venv .venv-win
.venv-win\Scripts\pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.venv-win\Scripts\pip install -r requirements-windows.txt
```

The folder must be writable for the user who starts the application.

## Optional

- PostgreSQL: without it the application uses `yolo_detection.db` (SQLite).
- Ollama with `llama3.2-vision`: only for "VLM Reason".
- `BaslerCameraHub`: needs the .NET 8 SDK and Basler pylon, only for Basler cameras.
