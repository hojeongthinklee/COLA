"""Shared settings of the S25 host scripts: repository paths, config.json, the LLM app package and APK, the NDK."""
import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent          # scripts/host
REPO = HERE.parents[1]


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _merge(base, extra):
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _expand(value, cola_dir):
    if isinstance(value, dict): return {key: _expand(item, cola_dir) for key, item in value.items()}
    if isinstance(value, list): return [_expand(item, cola_dir) for item in value]
    return value.replace('{cola_dir}', cola_dir) if isinstance(value, str) else value


def _load():
    cfg = json.loads((HERE/'config.json').read_text(encoding='utf-8-sig'))
    # Site settings (serial, other device paths) go in config.local.json or the file named by COLA_S25_CONFIG;
    # they are merged over config.json, which stays as released.
    local = Path(os.environ['COLA_S25_CONFIG']) if os.environ.get('COLA_S25_CONFIG') else HERE/'config.local.json'
    if local.exists():
        _merge(cfg, json.loads(local.read_text(encoding='utf-8-sig')))
    # Every device path is written relative to the one device directory, so moving it is one setting.
    cfg = _expand(cfg, cfg['cola_dir'])
    if not cfg.get('serial'):
        cfg['serial'] = os.environ.get('ANDROID_SERIAL', '')
    if not cfg['serial']:
        try:
            lines = subprocess.run(['adb', 'devices'], capture_output=True, text=True).stdout.splitlines()[1:]
        except FileNotFoundError:
            raise SystemExit('adb was not found. Put the platform-tools directory of the Android SDK on the PATH '
                             '(README, "Host").') from None
        devices = [x.split()[0] for x in lines if x.strip().endswith('device')]
        if len(devices) == 1:
            cfg['serial'] = devices[0]
    return cfg


CONFIG = _load()
PACKAGE = CONFIG['package']                      # the LLM app (tools/llmapp, built by tools/build_apks.sh)
APK = (REPO/CONFIG['apk']).resolve()
SDK = Path(os.environ.get('ANDROID_HOME') or os.environ.get('ANDROID_SDK_ROOT') or
           str(Path(os.environ.get('LOCALAPPDATA', str(Path.home())))/'Android/Sdk'))


def config():
    return copy.deepcopy(CONFIG)


def ndk_tool(name):
    """clang / clang++ of the NDK: $NDK if set, otherwise the newest NDK under the Android SDK."""
    roots = [Path(os.environ['NDK'])] if os.environ.get('NDK') else sorted(SDK.glob('ndk/*'))
    for root in reversed(roots):
        for path in root.glob('toolchains/llvm/prebuilt/*/bin/'+name+'*'):
            if path.name in (name, name+'.exe'):
                return path
    raise FileNotFoundError('Android NDK '+name+' not found; set NDK or ANDROID_HOME')
