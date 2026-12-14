# Deploy Component Counter on Render (Low-RAM Free Tier)

This repo is pre-configured with **`Dockerfile`**, **`render.yaml`**, and **`requirements-render.txt`** using **`models/best_int8.onnx` (`3.03 MB`)** so it fits comfortably inside Render's **512 MB RAM Free Tier**.

## Steps to Deploy (2 Minutes)

1. Push this project folder (including `Dockerfile`, `render.yaml`, `requirements-render.txt`, `local/`, and `models/`) to a **GitHub** repository.
2. Go to [dashboard.render.com](https://dashboard.render.com/) → **New +** → **Blueprint** (or **Web Service**).
3. Connect your GitHub repository — Render automatically detects `render.yaml` and `Dockerfile`.
4. Click **Apply / Create Web Service**.
5. Once live, open your `https://<your-app>.onrender.com` URL and use the **Upload Photo** tab to count components from any device (note: Render cloud servers don't have a USB camera attached, so live USB camera streaming runs locally via `python local/web_app.py`).
