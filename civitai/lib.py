from modules import shared, sd_models, sd_vae, hashes, ui_extra_networks, cache
from modules.paths import models_path
from datetime import datetime
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm
from PIL import Image
import tempfile
import requests
import shutil
import glob
import json
import time
import os
import io

base_url = 'https://civitai.com/api/v1'
user_agent = 'CivitaiLink:Automatic1111'
civil_ai_api_cache = cache.cache('civil_ai_api_sha256')

RST = '\033[0m'
BLUE = '\033[38;5;39m'
KAGGLE = 'KAGGLE_DATA_PROXY_TOKEN' in os.environ

resources = []

# ── Logging ───────────────────────────────────────────────────────────────────

def log(message: str) -> None:
    print(f'{BLUE}●{RST} Civitai: {message}')

# ── HTTP helpers ──────────────────────────────────────────────────────────────

def req(endpoint: str, method: str = 'GET', data=None, params=None,
        headers=None, timeout: int = 30, retries: int = 3):
    """Make an API request with timeout and exponential-backoff retry."""
    if headers is None:
        headers = {}
    headers['User-Agent'] = user_agent

    api_key = shared.opts.data.get('civitai_api_key', None)
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'

    if data is not None:
        headers['Content-Type'] = 'application/json'
        data = json.dumps(data)

    if not endpoint.startswith('/'):
        endpoint = '/' + endpoint
    if params is None:
        params = {}

    url = base_url + endpoint
    last_exc: Optional[Exception] = None

    for attempt in range(retries):
        try:
            response = requests.request(
                method, url,
                data=data, params=params, headers=headers,
                timeout=timeout,
            )
            if response.status_code != 200:
                raise Exception(f'Error: {response.status_code} {response.text}')
            return response.json()
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                wait = 2 ** attempt
                log(f'Request failed ({exc}), retrying in {wait}s...')
                time.sleep(wait)

    raise last_exc

# ── API calls ─────────────────────────────────────────────────────────────────

def get_all_by_hash(file_hashes: List[str]):
    return req('/model-versions/by-hash', method='POST', data=file_hashes)

# ── Directory helpers — honours custom paths from settings ────────────────────

def get_lora_dir() -> str:
    custom = shared.opts.data.get('civitai_folder_lora', '')
    if custom and Path(custom).is_dir():
        return custom
    return shared.cmd_opts.lora_dir

def get_locon_dir() -> str:
    custom = shared.opts.data.get('civitai_folder_lyco', '')
    if custom and Path(custom).is_dir():
        return custom
    try:
        return shared.cmd_opts.lyco_dir or get_lora_dir()
    except AttributeError:
        return get_lora_dir()

def get_model_dir() -> str:
    custom = shared.opts.data.get('civitai_folder_model', '')
    if custom and Path(custom).is_dir():
        return custom
    return (
        getattr(shared.cmd_opts, 'ckpt_dir', None)
        or getattr(shared.cmd_opts, 'ckpt_dirs', None)
        or sd_models.model_path
    )

# ── File-type helpers ─────────────────────────────────────────────────────────

def get_automatic_type(file_type: str) -> str:
    if file_type == 'Hypernetwork':
        return 'hypernet'
    return file_type.lower()

def get_automatic_name(file_type: str, filename: str, folder: str) -> str:
    path = Path(filename).resolve()
    folder_path = Path(folder).resolve()
    try:
        fullname = path.relative_to(folder_path)
    except ValueError:
        fullname = Path(path.name)
    if file_type == 'Checkpoint':
        return str(fullname)
    return str(fullname.with_suffix(''))

def has_preview(filename: str) -> bool:
    preview_exts = ui_extra_networks.allowed_preview_extensions()
    preview_exts = [*preview_exts, *[f'preview.{x}' for x in preview_exts]]
    for ext in preview_exts:
        if Path(filename).with_suffix(f'.{ext}').exists():
            return True
    return False

def has_info(filename: str) -> bool:
    return Path(filename).with_suffix('.json').exists()

# ── Resource scanning ─────────────────────────────────────────────────────────

def get_resources_in_folder(file_type: str, folder, exts=None, exts_exclude=None):
    exts = exts or []
    exts_exclude = exts_exclude or []
    folder = Path(folder).resolve()

    if not folder.exists():
        return []

    folder.mkdir(parents=True, exist_ok=True)

    automatic_type = get_automatic_type(file_type)
    candidates = [
        f for ext in exts
        for f in folder.rglob(f'*.{ext}')
        if not any(str(f).endswith(e) for e in exts_exclude)
    ]

    _resources = []
    cmd_opts_no_hashing = shared.cmd_opts.no_hashing
    shared.cmd_opts.no_hashing = False
    try:
        for f in sorted(candidates):
            if f.is_dir():
                continue
            try:
                name = f.stem
                automatic_name = get_automatic_name(file_type, str(f), str(folder))
                file_hash = hashes.sha256(str(f), f'{automatic_type}/{automatic_name}')
                _resources.append({
                    'type': file_type,
                    'name': name,
                    'hash': file_hash,
                    'path': str(f),
                    'hasPreview': has_preview(str(f)),
                    'hasInfo': has_info(str(f)),
                })
            except Exception as exc:
                log(f'Could not hash {f}: {exc}')
    finally:
        shared.cmd_opts.no_hashing = cmd_opts_no_hashing

    return _resources

# ── Batched API + cache ───────────────────────────────────────────────────────

# Built once at module level — avoids recreating it on every call
_BASE_LIST = {
    'SD 1':        'SD1',
    'SD 1.5':      'SD1',
    'SD 2':        'SD2',
    'SD 3':        'SD3',
    'SDXL':        'SDXL',
    'Pony':        'SDXL',
    'Illustrious': 'SDXL',
}

def get_all_by_hash_with_cache(file_hashes: List[str]):
    missing = [h for h in file_hashes if h not in civil_ai_api_cache]
    new_results: list = []

    for i in range(0, len(missing), 100):
        batch = missing[i:i + 100]
        try:
            new_results.extend(get_all_by_hash(batch))
        except Exception as exc:
            log(f'Batch hash lookup failed: {exc}')
            for h in batch:
                civil_ai_api_cache[h] = None
            continue

        # Polite rate-limiting between consecutive batches
        if i + 100 < len(missing):
            time.sleep(1)

    new_results.sort(
        key=lambda x: datetime.fromisoformat(x['createdAt'].rstrip('Z')),
        reverse=True,
    )

    found: set = set()
    for meta in new_results:
        for f in meta['files']:
            h = f['hashes']['SHA256'].lower()
            civil_ai_api_cache[h] = meta
            found.add(h)

    for h in set(missing) - found:
        civil_ai_api_cache[h] = None

    return [civil_ai_api_cache[h] for h in file_hashes if civil_ai_api_cache.get(h)]

# ── Resource list ─────────────────────────────────────────────────────────────

def load_resource_list(types=None):
    global resources
    if types is None:
        types = ['LORA', 'LoCon', 'Hypernetwork', 'TextualInversion',
                 'Checkpoint', 'VAE', 'Controlnet', 'Upscaler']

    res = [r for r in resources if r['type'] not in types]

    folders = {
        'LORA':             Path(get_lora_dir()),
        'LoCon':            Path(get_locon_dir()),
        'Hypernetwork':     Path(getattr(shared.cmd_opts, 'hypernetwork_dir', '') or ''),
        'TextualInversion': Path(getattr(shared.cmd_opts, 'embeddings_dir', '') or ''),
        'Checkpoint':       Path(get_model_dir()),
        'Controlnet':       Path(models_path) / 'ControlNet',
        'Upscaler':         Path(models_path) / 'ESRGAN',
        'VAE1':             Path(get_model_dir()),
        'VAE2':             Path(getattr(sd_vae, 'vae_path', '') or ''),
    }

    scan_map = {
        'LORA':             lambda: get_resources_in_folder(
                                'LORA', folders['LORA'],
                                ['pt', 'safetensors', 'ckpt']),
        'LoCon':            lambda: (
                                get_resources_in_folder(
                                    'LoCon', folders['LoCon'],
                                    ['pt', 'safetensors', 'ckpt'])
                                if folders['LORA'] != folders['LoCon'] else []),
        'Hypernetwork':     lambda: get_resources_in_folder(
                                'Hypernetwork', folders['Hypernetwork'],
                                ['pt', 'safetensors', 'ckpt']),
        'TextualInversion': lambda: get_resources_in_folder(
                                'TextualInversion', folders['TextualInversion'],
                                ['pt', 'bin', 'safetensors']),
        'Checkpoint':       lambda: get_resources_in_folder(
                                'Checkpoint', folders['Checkpoint'],
                                ['safetensors', 'ckpt'],
                                ['vae.safetensors', 'vae.ckpt']),
        'Controlnet':       lambda: get_resources_in_folder(
                                'Controlnet', folders['Controlnet'],
                                ['safetensors', 'ckpt'],
                                ['vae.safetensors', 'vae.ckpt']),
        'Upscaler':         lambda: get_resources_in_folder(
                                'Upscaler', folders['Upscaler'],
                                ['safetensors', 'ckpt', 'pt']),
        'VAE':              lambda: (
                                get_resources_in_folder(
                                    'VAE', folders['VAE1'],
                                    ['vae.pt', 'vae.safetensors', 'vae.ckpt'])
                                + get_resources_in_folder(
                                    'VAE', folders['VAE2'],
                                    ['pt', 'safetensors', 'ckpt'])),
    }

    for t in types:
        if t in scan_map:
            try:
                res += scan_map[t]()
            except Exception as exc:
                log(f'Error scanning {t} folder: {exc}')

    resources = res
    return resources

# ── Model lookup ──────────────────────────────────────────────────────────────

def get_model_by_hash(file_hash: str):
    found = [
        info for info in sd_models.checkpoints_list.values()
        if file_hash in (info.sha256, info.shorthash, info.hash)
    ]
    return found[0] if found else None

def get_resource_by_hash(hash: str):
    all_res = load_resource_list([])
    found = [
        r for r in all_res
        if hash.lower() == r['hash'] and r.get('downloading') is not True
    ]
    return found[0] if found else None

# ── Image helpers ─────────────────────────────────────────────────────────────

def resizer(b: bytes, size: int = 512) -> io.BytesIO:
    try:
        i = Image.open(io.BytesIO(b))
        w, h = i.size
        s = (size, int(h * size / w)) if w > h else (int(w * size / h), size)
        o = io.BytesIO()
        i.resize(s, Image.LANCZOS).save(o, format='PNG')
        o.seek(0)
        return o
    except Exception as exc:
        raise RuntimeError(f'Image resize failed: {exc}') from exc

def download_preview(url: str, dest_path: str, on_progress=None,
                     timeout: int = 60) -> None:
    dest = Path(dest_path).expanduser()
    if dest.exists():
        return

    try:
        response = requests.get(
            url, stream=True,
            headers={'User-Agent': user_agent},
            timeout=timeout,
        )
        response.raise_for_status()
        total = int(response.headers.get('content-length', 0))
        start_time = time.time()

        image_data = bytearray()
        current = 0
        for chunk in response.iter_content(chunk_size=8192):
            image_data.extend(chunk)
            current += len(chunk)
            if on_progress is not None:
                if on_progress(current, total, start_time):
                    raise Exception('Download cancelled')

        resized = resizer(bytes(image_data))

        if KAGGLE:
            import sd_image_encryption  # type: ignore
            img = Image.open(resized)
            imginfo = img.info or {}
            if not all(k in imginfo for k in ['Encrypt', 'EncryptPwdSha']):
                sd_image_encryption.EncryptedImage.from_image(img).save(dest)
        else:
            dest.write_bytes(resized.read())

    except Exception as exc:
        log(f'Preview download failed for {dest}: {exc}')
        if dest.exists():
            dest.unlink()

def update_resource_preview(hash: str, preview_url: str) -> None:
    for res in [r for r in load_resource_list([]) if r['hash'] == hash.lower()]:
        preview_path = Path(res['path']).with_suffix('.preview.png')
        download_preview(preview_url, str(preview_path))

# ── Per-file metadata fetch (used by the watcher) ─────────────────────────────

# Maps file extension → (resource_type, automatic_type_hint)
EXT_TYPE_MAP = {
    '.safetensors': None,   # resolved by folder
    '.ckpt':        None,
    '.pt':          None,
    '.bin':         'TextualInversion',
}

# Maps extension → list of types that can produce it (used in type detection)
FOLDER_TYPE_MAP: dict = {}   # populated lazily in fetch_metadata_for_file

BASE_LIST_GLOBAL = {
    'SD 1':        'SD1',
    'SD 1.5':      'SD1',
    'SD 2':        'SD2',
    'SD 3':        'SD3',
    'SDXL':        'SDXL',
    'Pony':        'SDXL',
    'Illustrious': 'SDXL',
}

def _detect_resource_type(filepath: str) -> str:
    """Guess the resource type from which folder the file lives in."""
    from modules.paths import models_path as mp
    p = Path(filepath).resolve()

    checks = [
        (Path(get_lora_dir()).resolve(),    'LORA'),
        (Path(get_locon_dir()).resolve(),   'LoCon'),
        (Path(mp) / 'ControlNet',          'Controlnet'),
        (Path(mp) / 'ESRGAN',              'Upscaler'),
    ]
    for folder, rtype in checks:
        try:
            p.relative_to(folder)
            return rtype
        except ValueError:
            pass

    # VAE heuristic: filename contains 'vae'
    if 'vae' in p.stem.lower():
        return 'VAE'

    ext = p.suffix.lower()
    if ext == '.bin':
        return 'TextualInversion'

    # Default to Checkpoint for .safetensors / .ckpt / .pt in model dir
    return 'Checkpoint'


def fetch_metadata_for_file(filepath: str) -> bool:
    """
    Compute the SHA-256 of *filepath*, query Civitai, and write the
    .json sidecar + preview image if they don't already exist.

    Returns True if at least one piece of metadata was written.
    """
    p = Path(filepath)
    if not p.is_file():
        return False

    resource_type = _detect_resource_type(filepath)
    automatic_type = get_automatic_type(resource_type)

    # Determine the folder used for the automatic_name calculation
    from modules.paths import models_path as mp
    folder_map = {
        'LORA':             get_lora_dir(),
        'LoCon':            get_locon_dir(),
        'Checkpoint':       get_model_dir(),
        'VAE':              get_model_dir(),
        'Controlnet':       str(Path(mp) / 'ControlNet'),
        'Upscaler':         str(Path(mp) / 'ESRGAN'),
        'Hypernetwork':     str(getattr(__import__('modules').shared.cmd_opts,
                                        'hypernetwork_dir', '') or ''),
        'TextualInversion': str(getattr(__import__('modules').shared.cmd_opts,
                                        'embeddings_dir', '') or ''),
    }
    folder = folder_map.get(resource_type, get_model_dir())
    automatic_name = get_automatic_name(resource_type, filepath, folder)

    try:
        file_hash = hashes.sha256(filepath, f'{automatic_type}/{automatic_name}')
    except Exception as exc:
        log(f'Could not hash {p.name}: {exc}')
        return False

    if file_hash is None:
        log(f'Hash returned None for {p.name}, skipping')
        return False

    # Check Civitai
    try:
        results = get_all_by_hash([file_hash])
    except Exception as exc:
        log(f'API lookup failed for {p.name}: {exc}')
        return False

    if not results:
        log(f'No Civitai entry found for {p.name}')
        return False

    meta = results[0]
    wrote = False

    # ── .json sidecar ────────────────────────────────────────────────────────
    info_path = p.with_suffix('.json')
    if not info_path.exists():
        data = {
            'activation text': ', '.join(meta.get('trainedWords', [])),
            'sd version': next(
                (v for k, v in BASE_LIST_GLOBAL.items() if k in meta.get('baseModel', '')), ''
            ),
            'modelId':        meta['modelId'],
            'modelVersionId': meta['id'],
            'sha256':         file_hash.upper(),
        }
        try:
            info_path.write_text(json.dumps(data, indent=4), encoding='utf-8')
            log(f'Info saved  → {info_path.name}')
            wrote = True
        except Exception as exc:
            log(f'Could not write info for {p.name}: {exc}')

    # ── Preview image ────────────────────────────────────────────────────────
    preview_path = p.with_suffix('.preview.png')
    if not preview_path.exists():
        images = meta.get('images', [])
        preview_url = next(
            (img['url'] for img in images
             if not img['url'].lower().endswith(('.mp4', '.gif'))),
            None,
        )
        if preview_url:
            download_preview(preview_url, str(preview_path))
            if preview_path.exists():
                log(f'Preview saved → {preview_path.name}')
                wrote = True

    # ── Update global resource cache ─────────────────────────────────────────
    civil_ai_api_cache[file_hash] = meta

    return wrote
