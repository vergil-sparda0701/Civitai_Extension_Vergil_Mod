import launch

# filetype: used by civitai lib for file validation
if not launch.is_installed('filetype'):
    launch.run_pip('install filetype', 'requirements for civitai extension')

# watchdog: real-time filesystem monitoring for auto metadata detection
# Falls back to polling if unavailable — not a hard requirement
if not launch.is_installed('watchdog'):
    try:
        launch.run_pip('install watchdog', 'civitai extension: real-time model watcher')
    except Exception as e:
        print(f'Civitai: Could not install watchdog ({e}). Polling fallback will be used.')
