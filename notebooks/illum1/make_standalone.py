"""Regenerate the embedded illum1_common copies inside the standalone Molab notebooks.

Mirrors the Marimo-GPU-box tools/make_standalone.py for the illum1 lane: edit
illum1_common.py, run this script, commit the notebooks. Never hand-edit the embedded
blocks between the markers inside 0x_*.py.
"""

import base64
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).parent
MODULE = HERE / "illum1_common.py"
BEGIN = "# >>> EMBEDDED illum1_common (written by make_standalone.py; do not edit) >>>"
END = "# <<< END EMBEDDED illum1_common <<<"

src = MODULE.read_bytes()
version = re.search(r'^VERSION = "([^"]+)"', src.decode(), re.M).group(1)
md5 = hashlib.md5(src).hexdigest()
b64 = base64.b64encode(src).decode()

lines = [
    BEGIN,
    "    import base64 as _b64",
    "    import hashlib as _hl",
    "    import importlib.util as _ilu",
    "    from pathlib import Path as _P",
    "",
    f'    _MODULE_VERSION = "{version}"',
    f'    _MODULE_MD5 = "{md5}"',
    "    _MODULE_B64 = (",
]
lines += [f'        "{b64[i:i + 96]}"' for i in range(0, len(b64), 96)]
lines += [
    "    )",
    "    _src = _b64.b64decode(_MODULE_B64)",
    '    assert _hl.md5(_src).hexdigest() == _MODULE_MD5, "embedded shared module is corrupt"',
    "    WORK_ROOT.mkdir(parents=True, exist_ok=True)",
    "    _dir = WORK_ROOT / 'common'",
    "    _dir.mkdir(parents=True, exist_ok=True)",
    "    (_dir / 'illum1_common.py').write_bytes(_src)",
    "    _spec = _ilu.spec_from_file_location('illum1_common', _dir / 'illum1_common.py')",
    "    ic = _ilu.module_from_spec(_spec)",
    "    _spec.loader.exec_module(ic)",
    "    assert ic.VERSION == _MODULE_VERSION",
    '    print(f"[illum1] common {ic.VERSION} (embedded {_MODULE_VERSION}) at {_dir}")',
    END,
]
block = "\n".join(lines)

notebooks = sorted(HERE.glob("0*.py"))
assert len(notebooks) == 3, f"expected 3 notebooks, found {notebooks}"
pattern = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.S)
for nb in notebooks:
    text = nb.read_text()
    assert pattern.search(text), f"{nb.name}: embedded markers not found (is the stub cell present?)"
    nb.write_text(pattern.sub(lambda _: block, text))
    print(f"embedded illum1_common {version} ({md5[:8]}...) into {nb.name}")
