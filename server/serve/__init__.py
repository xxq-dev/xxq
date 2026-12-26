"""serve - plan v0.3 P8: the API layer (text in, token ids to the engine, text deltas out)."""
import sys
from pathlib import Path as _Path

# xxq ships Jinja2/MarkupSafe (and optional pure-Python deps in release bundles) under server/vendor,
# plus ABI-specific native wheels (Pillow, psutil, rpds-py) under server/vendor-py<major><minor>.
_SERVER_DIR = _Path(__file__).resolve().parents[1]
_VENDOR = _SERVER_DIR / "vendor"
_VENDOR_ABI = _SERVER_DIR / f"vendor-py{sys.version_info[0]}{sys.version_info[1]}"
for _p in (_VENDOR, _VENDOR_ABI):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None
