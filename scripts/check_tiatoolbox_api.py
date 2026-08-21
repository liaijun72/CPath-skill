#!/usr/bin/env python3
"""Check that the local TIAToolbox API still matches ``hovernet_segment.py``.

TIAToolbox has already broken its HoverNet API once (``NucleusInstanceSegmentor``
deprecated, ``predict()``/``.dat`` removed in favour of ``MultiTaskSegmentor.run()``
with dict/zarr/AnnotationStore output). This read-only checker inspects the API and
reports whether the current ``hovernet_segment.py`` is still compatible.

It works in two ways:

1. Source inspection (recommended for a local checkout)::

       python check_tiatoolbox_api.py --tiatoolbox_root <repo-root>

   ``<repo-root>`` is the directory that contains the ``tiatoolbox`` package
   (e.g. ``E:\\Desktop\\DLCourse\\skill\\tiatoolbox-2.1.3``). No imports are made,
   so this works even before the TIAToolbox environment is fully installed.

2. Installed-package inspection::

       python check_tiatoolbox_api.py

   This imports ``tiatoolbox`` from the active environment and introspects the
   class/method signatures. Run it inside the dedicated HoverNet environment.

The exit code is 0 when compatible, 1 when a mismatch or unknown API is detected.
"""

import argparse
import inspect
import re
import sys
from pathlib import Path


ENGINE_DIRS = ["models", "engine"]


def find_package_root(repo_root):
    """Return the path to the ``tiatoolbox`` package inside a repo root."""
    root = Path(repo_root)
    if (root / "tiatoolbox").is_dir():
        return root / "tiatoolbox"
    # Handle a path that already points at the package itself.
    if root.name == "tiatoolbox" and (root / "models").is_dir():
        return root
    return None


def read_text(path):
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return None


def extract_signature(text, func_name):
    """Return the full ``def <func_name>(...)`` text up to the closing paren."""
    marker = f"def {func_name}("
    idx = text.find(marker)
    if idx == -1:
        return None
    depth = 0
    i = idx + len("def ")
    while i < len(text):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[idx : i + 1]
        i += 1
    return None


def class_deprecated(text, class_name):
    """Best-effort detection of a deprecation note for a class."""
    idx = text.find(f"class {class_name}")
    if idx == -1:
        return False
    window = text[idx : idx + 3000]
    return "deprecat" in window.lower()


def source_inspect(package_root):
    engine_root = package_root.joinpath(*ENGINE_DIRS)
    nis_path = engine_root / "nucleus_instance_segmentor.py"
    mt_path = engine_root / "multi_task_segmentor.py"

    result = {"method": "source", "version": None, "engines": {}}

    init_py = package_root / "__init__.py"
    if init_py.exists():
        text = read_text(init_py) or ""
        m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
        if m:
            result["version"] = m.group(1)
    if result["version"] is None:
        m = re.search(r"tiatoolbox[-_]([0-9][0-9a-zA-Z.\-]*)", str(package_root.parent.name))
        if m:
            result["version"] = m.group(1)

    for key, path in (("nucleus_instance_segmentor", nis_path), ("multi_task_segmentor", mt_path)):
        info = {"exists": path.exists()}
        if not info["exists"]:
            result["engines"][key] = info
            continue
        text = read_text(path) or ""
        info["deprecated"] = class_deprecated(text, "NucleusInstanceSegmentor")
        info["__init__"] = extract_signature(text, "__init__")
        info["run"] = extract_signature(text, "run")
        info["predict"] = extract_signature(text, "predict")
        info["mentions_wsireader_kwargs"] = "wsireader_kwargs" in text
        info["output_types"] = sorted(
            {t for t in ("dict", "zarr", "annotationstore", "qupath") if f'"{t}"' in text or f"'{t}'" in text}
        )
        result["engines"][key] = info

    return result


def import_inspect():
    try:
        import tiatoolbox
        from tiatoolbox.models import MultiTaskSegmentor, NucleusInstanceSegmentor
    except Exception as e:  # noqa: BLE001
        return {
            "method": "import",
            "error": f"cannot import tiatoolbox: {e}",
            "version": None,
            "engines": {},
        }

    def sig(obj):
        try:
            return str(inspect.signature(obj))
        except (TypeError, ValueError):
            return "<unavailable>"

    return {
        "method": "import",
        "version": getattr(tiatoolbox, "__version__", None),
        "engines": {
            "nucleus_instance_segmentor": {
                "exists": True,
                "deprecated": "deprecat" in (NucleusInstanceSegmentor.__doc__ or "").lower(),
                "__init__": f"NucleusInstanceSegmentor{sig(NucleusInstanceSegmentor.__init__)}",
                "run": f"run{sig(NucleusInstanceSegmentor.run)}",
                "predict": "predict" if hasattr(NucleusInstanceSegmentor, "predict") else None,
                "output_types": [],
            },
            "multi_task_segmentor": {
                "exists": True,
                "deprecated": "deprecat" in (MultiTaskSegmentor.__doc__ or "").lower(),
                "__init__": f"MultiTaskSegmentor{sig(MultiTaskSegmentor.__init__)}",
                "run": f"run{sig(MultiTaskSegmentor.run)}",
                "predict": "predict" if hasattr(MultiTaskSegmentor, "predict") else None,
                "output_types": [],
            },
        },
    }


def assess(result):
    """Compare the inspected API with what ``hovernet_segment.py`` expects."""
    checks = []

    if result.get("error"):
        checks.append(("FAIL", "无法导入/定位 tiatoolbox", result["error"]))
        return checks

    mt = result["engines"].get("multi_task_segmentor", {})
    if not mt.get("exists"):
        checks.append(("FAIL", "MultiTaskSegmentor 不存在", "当前 hovernet_segment.py 依赖该类"))
    else:
        init_sig = mt.get("__init__") or ""
        run_sig = mt.get("run") or ""
        checks.append(("PASS" if "model" in init_sig and "weights" in init_sig else "WARN",
                       "MultiTaskSegmentor 构造参数应为 model / weights",
                       init_sig))
        checks.append(("PASS" if "device" in init_sig else "WARN",
                       "构造参数应包含 device",
                       init_sig))
        checks.append(("PASS" if "num_workers" in init_sig else "WARN",
                       "构造参数应包含 num_workers",
                       init_sig))
        checks.append(("PASS" if "run" in mt else "FAIL",
                       "应存在 run() 方法（而非 predict()）",
                       run_sig or "run() 未找到"))
        for param in ("patch_mode", "output_type", "save_dir", "wsireader_kwargs", "overwrite"):
            if param == "wsireader_kwargs":
                ok = "wsireader_kwargs" in run_sig or bool(mt.get("mentions_wsireader_kwargs"))
            else:
                ok = param in run_sig
            checks.append(("PASS" if ok else "WARN", f"run() 应支持 {param}", run_sig))

    nis = result["engines"].get("nucleus_instance_segmentor", {})
    if nis.get("exists") and nis.get("deprecated"):
        checks.append(("INFO", "NucleusInstanceSegmentor 已弃用", "继续使用 MultiTaskSegmentor"))
    elif nis.get("exists") and "pretrained_model" in (nis.get("__init__") or ""):
        checks.append(("WARN", "检测到旧版 API（pretrained_model）", "hovernet_segment.py 需要回退到旧调用"))

    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiatoolbox_root", default=None, help="Repo root containing the tiatoolbox package")
    args = parser.parse_args()

    if args.tiatoolbox_root:
        package_root = find_package_root(args.tiatoolbox_root)
        if package_root is None:
            print(f"未在 {args.tiatoolbox_root} 下找到 tiatoolbox 包")
            sys.exit(1)
        result = source_inspect(package_root)
    else:
        result = import_inspect()

    print(f"TIAToolbox API 检查（{result.get('method')}）")
    if result.get("version"):
        print(f"版本: {result['version']}")
    if result.get("error"):
        print(f"错误: {result['error']}")

    for name, info in result.get("engines", {}).items():
        if not info.get("exists"):
            print(f"\n[{name}] 不存在")
            continue
        print(f"\n[{name}]" + ("  (已弃用)" if info.get("deprecated") else ""))
        for field in ("__init__", "run", "predict"):
            val = info.get(field)
            if val:
                print(f"  {field}: {val}")
        if info.get("output_types"):
            print(f"  output_type: {', '.join(info['output_types'])}")

    print("\n兼容性结论（针对 hovernet_segment.py）：")
    failed = False
    for level, item, detail in assess(result):
        print(f"  [{level}] {item}")
        if detail:
            print(f"         {detail}")
        if level == "FAIL":
            failed = True

    if failed:
        print("\n结果：不兼容，需按上述差异调整 hovernet_segment.py。")
        sys.exit(1)
    print("\n结果：与当前 hovernet_segment.py 基本兼容（WARN 项请人工复核）。")


if __name__ == "__main__":
    main()
