from modules.script_callbacks import on_app_started, on_ui_settings, on_ui_tabs
from modules import sd_vae, shared
from pathlib import Path
import gradio as gr
import threading
import json
import time

import civitai.lib as civitai
import civitai.watcher as watcher

lock = threading.Lock()

# All resource types that can have info/preview files
TYPES = ['LORA', 'LoCon', 'Hypernetwork', 'TextualInversion',
         'Checkpoint', 'VAE', 'Controlnet', 'Upscaler']

BASE_LIST = {
    'SD 1':        'SD1',
    'SD 1.5':      'SD1',
    'SD 2':        'SD2',
    'SD 3':        'SD3',
    'SDXL':        'SDXL',
    'Pony':        'SDXL',
    'Illustrious': 'SDXL',
}

# ── Status log (shown in the UI tab) ─────────────────────────────────────────

_log_lines: list[str] = []
_log_lock = threading.Lock()
MAX_LOG_LINES = 200


def _push_log(msg: str) -> None:
    ts = time.strftime('%H:%M:%S')
    line = f'[{ts}] {msg}'
    with _log_lock:
        _log_lines.append(line)
        if len(_log_lines) > MAX_LOG_LINES:
            _log_lines.pop(0)


def _get_log() -> str:
    with _log_lock:
        return '\n'.join(reversed(_log_lines))


# Patch civitai.log so every message also goes to the UI log
_orig_log = civitai.log


def _patched_log(message: str) -> None:
    _orig_log(message)
    _push_log(message)


civitai.log = _patched_log

# ── Metadata fetch helpers ────────────────────────────────────────────────────


def load_info():
    """Fetch missing .json sidecar files for all known resources."""
    try:
        missing = [r for r in civitai.load_resource_list()
                   if r['type'] in TYPES and not r['hasInfo']]
        if not missing:
            civitai.log('All resources already have info files')
            return

        civitai.log(f'Found {len(missing)} resource(s) without info files')
        hashes = [r['hash'] for r in missing]
        results = civitai.get_all_by_hash_with_cache(hashes)
        if not results:
            civitai.log('Civitai returned no results for missing info')
            return

        n = 0
        for r in results:
            if r is None:
                continue
            for f in r['files']:
                if 'hashes' not in f or 'SHA256' not in f['hashes']:
                    continue
                sha256 = f['hashes']['SHA256']
                if sha256.lower() not in hashes:
                    continue

                data = {
                    'activation text': ', '.join(r.get('trainedWords', [])),
                    'sd version': next(
                        (v for k, v in BASE_LIST.items() if k in r.get('baseModel', '')), ''
                    ),
                    'modelId':        r['modelId'],
                    'modelVersionId': r['id'],
                    'sha256':         sha256.upper(),
                }

                for res in [x for x in missing if sha256.lower() == x['hash']]:
                    try:
                        path = Path(res['path']).with_suffix('.json')
                        path.write_text(json.dumps(data, indent=4), encoding='utf-8')
                        n += 1
                    except Exception as exc:
                        civitai.log(f'Could not write info for {res["path"]}: {exc}')

        civitai.log(f'Info scan complete — wrote {n} file(s)')

    except Exception as exc:
        civitai.log(f'load_info failed: {exc}')


def load_preview():
    """Download missing preview images for all known resources."""
    try:
        missing_resources = [r for r in civitai.load_resource_list()
                             if r['type'] in TYPES and not r['hasPreview']]
        if not missing_resources:
            civitai.log('All resources already have preview images')
            return

        civitai.log(f'Found {len(missing_resources)} resource(s) without previews')
        missing_hashes = [r['hash'] for r in missing_resources]
        results = civitai.get_all_by_hash_with_cache(missing_hashes)
        if not results:
            civitai.log('Civitai returned no results for missing previews')
            return

        n = 0
        for r in results:
            if r is None:
                continue
            for f in r['files']:
                if 'hashes' not in f or 'SHA256' not in f['hashes']:
                    continue
                sha256 = f['hashes']['SHA256']
                if sha256.lower() not in missing_hashes:
                    continue

                images = r.get('images', [])
                preview = next(
                    (p for p in images
                     if not p['url'].lower().endswith(('.mp4', '.gif'))),
                    None,
                )
                if preview is None:
                    continue

                try:
                    civitai.update_resource_preview(sha256, preview['url'])
                    n += 1
                except Exception as exc:
                    civitai.log(f'Preview update failed for {sha256}: {exc}')

        civitai.log(f'Preview scan complete — downloaded {n} image(s)')

    except Exception as exc:
        civitai.log(f'load_preview failed: {exc}')


def _run_full_scan() -> None:
    """Run info + preview scan under the lock."""
    with lock:
        civitai.log('── Starting full metadata scan ──')
        load_info()
        load_preview()
        civitai.log('── Full scan finished ──')


# ── Watched directories ───────────────────────────────────────────────────────


def _get_watch_dirs() -> list[str]:
    from modules.paths import models_path
    dirs = []
    candidates = [
        civitai.get_model_dir(),
        civitai.get_lora_dir(),
        civitai.get_locon_dir(),
        str(Path(models_path) / 'ControlNet'),
        str(Path(models_path) / 'ESRGAN'),
        str(getattr(shared.cmd_opts, 'hypernetwork_dir', '') or ''),
        str(getattr(shared.cmd_opts, 'embeddings_dir', '') or ''),
    ]
    seen = set()
    for d in candidates:
        p = Path(d) if d else None
        if p and p.is_dir() and str(p) not in seen:
            dirs.append(str(p))
            seen.add(str(p))
    return dirs


# ── App startup ───────────────────────────────────────────────────────────────


def app(_: gr.Blocks, _app):
    # 1. Initial full scan (background)
    t = threading.Thread(target=_run_full_scan, daemon=True, name='civitai-initial-scan')
    t.start()

    # 2. File watcher (detects new downloads in real time)
    watch_dirs = _get_watch_dirs()
    watcher.start(watch_dirs)


# ── UI Tab ────────────────────────────────────────────────────────────────────


def _build_tab():
    with gr.Blocks() as tab:
        gr.Markdown('## Civitai Extension')
        gr.Markdown(
            'Automatically fetches metadata (info files + preview images) for all your '
            'local models, LoRAs, embeddings, and more. New downloads are detected in '
            'real time — no restart needed.'
        )

        with gr.Row():
            scan_btn = gr.Button('🔄 Scan all models now', variant='primary')
            clear_btn = gr.Button('🗑 Clear log')

        status_box = gr.Textbox(
            label='Activity log (newest first)',
            value=_get_log,
            lines=20,
            max_lines=20,
            interactive=False,
            every=3,           # auto-refresh every 3 seconds
        )

        def do_scan():
            threading.Thread(target=_run_full_scan, daemon=True).start()
            return '⏳ Scan started — check the log below…'

        def do_clear():
            with _log_lock:
                _log_lines.clear()
            return ''

        scan_btn.click(fn=do_scan, outputs=status_box)
        clear_btn.click(fn=do_clear, outputs=status_box)

    return [(tab, 'Civitai', 'civitai_tab')]


# ── Settings ──────────────────────────────────────────────────────────────────


def on_settings():
    section = ('civitai_extension', 'Civitai')
    shared.opts.add_option(
        'civitai_api_key',
        shared.OptionInfo('', 'Your Civitai API Key', section=section),
    )
    shared.opts.add_option(
        'civitai_hashify_resources',
        shared.OptionInfo(
            True,
            'Include resource hashes in image metadata (for resource auto-detection on Civitai)',
            section=section,
        ),
    )
    shared.opts.add_option(
        'civitai_folder_model',
        shared.OptionInfo('', 'Models directory (leave blank to use default)', section=section),
    )
    shared.opts.add_option(
        'civitai_folder_lora',
        shared.OptionInfo('', 'LoRA directory (leave blank to use default)', section=section),
    )
    shared.opts.add_option(
        'civitai_folder_lyco',
        shared.OptionInfo('', 'LyCORIS directory (leave blank to use default)', section=section),
    )


on_app_started(app)
on_ui_settings(on_settings)
on_ui_tabs(_build_tab)
