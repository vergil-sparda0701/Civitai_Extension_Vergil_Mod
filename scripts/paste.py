from modules import sd_vae, shared, processing as P
import json
import re
import os

import civitai.lib as civitai

create_infotext = P.create_infotext

# Cache: generation_params string → resource hash dict
# Cleared on each new generation via the patched create_infotext.
_resource_hash_cache: dict = {}


def insert_infotext(*args, **kwargs):
    infotext = create_infotext(*args, **kwargs)
    if not isinstance(infotext, str):
        return infotext
    if shared.opts.data.get('civitai_hashify_resources', True):
        hashes = civitai_hashes(infotext)
        if hashes:
            infotext = merge_infotext(infotext, hashes)
    return infotext


P.create_infotext = insert_infotext


def merge_infotext(infotext: str, hashtext: dict) -> str:
    hashes_match = re.search(r'Hashes:\s*(\{.*?\})', infotext)
    if hashes_match:
        try:
            existing = json.loads(hashes_match.group(1))
        except json.JSONDecodeError:
            existing = {}
        existing.update(hashtext)
        merged = f'Hashes: {json.dumps(existing)}'
        infotext = re.sub(r'Hashes:\s*\{.*?\}', merged, infotext)
    else:
        infotext += f', Hashes: {json.dumps(hashtext)}'
    return infotext


def civitai_hashes(infotext: str) -> dict:
    if not shared.opts.data.get('civitai_hashify_resources', True):
        return {}

    # Return cached result for identical infotext within the same session
    if infotext in _resource_hash_cache:
        return _resource_hash_cache[infotext]

    additional_network_type_map = {'lora': 'LORA', 'hypernet': 'Hypernetwork'}
    additional_network_pattern = (
        r'<(lora|hypernet):([a-zA-Z0-9_\.\-\s]+):([0-9.]+)(?:[:].*)?>'
    )
    model_hash_pattern = r'Model hash: ([0-9a-fA-F]{10})'

    parts = infotext.strip().split('\n', 1)
    prompt = parts[0].strip()
    rest = parts[1] if len(parts) > 1 else ''

    negative_prompt = ''
    generation_params = rest
    if rest.startswith('Negative prompt:'):
        neg_parts = rest.split('\n', 1)
        negative_prompt = neg_parts[0][len('Negative prompt:'):].strip()
        generation_params = neg_parts[1] if len(neg_parts) > 1 else ''

    all_resources = civitai.load_resource_list([])
    resource_hashes: dict = {}

    # VAE
    if sd_vae.loaded_vae_file is not None:
        vae_name = os.path.splitext(sd_vae.get_filename(sd_vae.loaded_vae_file))[0]
        vae_matches = [r for r in all_resources if r['type'] == 'VAE' and r['name'] == vae_name]
        if vae_matches:
            resource_hashes['vae'] = vae_matches[0]['hash'][:10]

    # Textual inversions / embeddings
    for embedding in [r for r in all_resources if r['type'] == 'TextualInversion']:
        # re.escape handles names with special regex characters
        try:
            pattern = re.compile(
                r'(?<![^\s:(|\[\]])' + re.escape(embedding['name']) + r'(?![^\s:)|\[\]\,])',
                re.MULTILINE | re.IGNORECASE,
            )
        except re.error:
            continue
        if pattern.search(prompt) or pattern.search(negative_prompt):
            resource_hashes[f'embed:{embedding["name"]}'] = embedding['hash'][:10]

    # LoRA / Hypernetwork networks in prompt
    for match in re.findall(additional_network_pattern, prompt):
        network_type, network_name, _ = match
        resource_type = additional_network_type_map[network_type]
        matched = [
            r for r in all_resources
            if r['type'] == resource_type and (
                r['name'].lower() == network_name.lower()
                or r['name'].lower().split('-')[0] == network_name.lower()
            )
        ]
        if matched:
            resource_hashes[f'{network_type}:{network_name}'] = matched[0]['hash'][:10]

    # Checkpoint
    model_match = re.search(model_hash_pattern, generation_params)
    if model_match:
        model_hash = model_match.group(1)
        matched = [
            r for r in all_resources
            if r['type'] == 'Checkpoint' and r['hash'].startswith(model_hash)
        ]
        if matched:
            resource_hashes['model'] = matched[0]['hash'][:10]

    _resource_hash_cache[infotext] = resource_hashes
    return resource_hashes
