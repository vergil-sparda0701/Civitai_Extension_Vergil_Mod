# Civitai Extension for Automatic1111

Connects your Stable Diffusion WebUI to [Civitai](https://civitai.com), automatically fetching metadata and preview images for **all** your local models — both existing ones and new downloads — without any manual action.

## How it works

```
WebUI starts
    └─ Initial full scan ──► finds every model/LoRA/embedding without
    │                         a .json or preview image ──► fetches from Civitai
    │
    └─ File watcher starts ──► monitors all model directories in real time
                               (watchdog) or by periodic poll (fallback)
                                   │
                               New .safetensors / .ckpt / .pt / .bin detected
                                   │
                               10-second debounce (waits for download to finish)
                                   │
                               SHA-256 hash ──► Civitai API
                                   │
                               Writes  model.json  +  model.preview.png
```

## Supported model types

| Type | Info file | Preview image |
|------|-----------|---------------|
| Checkpoint | ✅ | ✅ |
| LoRA / LoCon | ✅ | ✅ |
| Hypernetwork | ✅ | ✅ |
| Textual Inversion | ✅ | ✅ |
| VAE | ✅ | ✅ |
| ControlNet | ✅ | ✅ |
| Upscaler (ESRGAN) | ✅ | ✅ |

## UI Tab

A **Civitai** tab appears in the WebUI with:
- **Scan all models now** button — manually trigger a full re-scan at any time
- **Activity log** — live feed of what the extension is doing (auto-refreshes every 3 s)
- **Clear log** button

## Settings  *(Settings → Civitai)*

| Option | Description |
|--------|-------------|
| `civitai_api_key` | Your Civitai API key (required for adult content or private models) |
| `civitai_hashify_resources` | Embed resource hashes in image metadata (default: on) |
| `civitai_folder_model` | Custom checkpoints directory (blank = use default) |
| `civitai_folder_lora` | Custom LoRA directory (blank = use default) |
| `civitai_folder_lyco` | Custom LyCORIS directory (blank = use default) |

## Requirements

Installed automatically on first launch:
- `filetype` — file type validation
- `watchdog` — real-time filesystem monitoring (optional; falls back to 30-second polling if unavailable)

## File layout

```
sd_civitai_extension/
├── install.py                 # auto-installs pip dependencies
├── civitai/
│   ├── lib.py                 # API client, resource scanning, per-file metadata fetch
│   ├── watcher.py             # filesystem watcher + debounce worker  ← NEW
│   └── opencc_utils.py        # Chinese text conversion helper
└── scripts/
    ├── script.py              # startup hooks, UI tab, settings
    └── paste.py               # injects resource hashes into image infotext
```

## Changelog

### v2 — auto-detection of new downloads
- **`civitai/watcher.py`** (new) — real-time `watchdog` observer with 10-second debounce and polling fallback
- **`civitai/lib.py`** — added `fetch_metadata_for_file()` for single-file hash + API + write
- **`scripts/script.py`** — starts the watcher on app launch; adds a **Civitai** UI tab with live log and manual scan button
- **`install.py`** — auto-installs `watchdog`

### v1 — bug fixes & robustness
- Custom folder settings were ignored → now honoured
- Missing folder no longer crashes scanner
- Per-file hash errors are caught individually
- HTTP retry with exponential backoff + timeouts
- Daemon threads don't block WebUI shutdown
- Resource hash caching in paste.py
- OpenCC converter instance caching

## Credits

An improved version of [CivitAI Extension](https://github.com/gutris1/sd_civitai_extension) by its original authors.

---

## ☕ Support the project

If this extension saves you time and you'd like to support its development, a coffee is always appreciated!

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/danielgs20019)

Every contribution helps keep the project maintained and motivates new features. Thank you! 🙏