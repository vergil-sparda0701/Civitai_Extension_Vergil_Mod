from modules import shared, launch_utils, errors
import json
import os

# Cached converter instance — avoids re-creating OpenCC on every call
_converter_cache = None
_converter_config: str = ''


def install_opencc():
    try:
        import opencc  # noqa: F401
    except ImportError:
        try:
            launch_utils.run_pip('install OpenCC', 'OpenCC')
        except Exception:
            errors.report('Civitai: Error installing OpenCC', exc_info=True)


def read_config():
    config_dsc = ['Disable']
    try:
        import opencc
        for config in opencc.CONFIGS:
            try:
                config_name = os.path.splitext(config)[0]
                with open(os.path.join(opencc._opencc_share_dir, config), 'r', encoding='utf-8') as f:
                    config_dsc.append(f"{config_name}: {json.load(f).get('name', config_name)}")
            except Exception as e:
                print(f'Civitai: Error reading OpenCC config {config}: {e}')
    except ImportError:
        config_dsc.append('Click refresh to install OpenCC')
    return config_dsc


class Placeholder:
    @staticmethod
    def convert(text: str) -> str:
        return text


def converter():
    """Return a cached OpenCC converter (or Placeholder) for the currently configured option."""
    global _converter_cache, _converter_config

    config_value = getattr(shared.opts, 'civitai_convert_chinese', 'Disable')
    config = config_value.partition(':')[0].strip()

    if config in ('Disable', ''):
        _converter_cache = None
        _converter_config = config
        return Placeholder

    # Return cached instance if config hasn't changed
    if _converter_cache is not None and _converter_config == config:
        return _converter_cache

    try:
        install_opencc()
        import opencc
        _converter_cache = opencc.OpenCC(config)
        _converter_config = config
        return _converter_cache
    except Exception:
        errors.report('Civitai: Error initializing OpenCC', exc_info=True)
        _converter_cache = None
        return Placeholder
