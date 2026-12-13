"""input/ 配下の入力ファイル列挙（サブフォルダ対応）。

depth の意味:
  0  = input/ 直下のみ（従来動作）
  1  = 直下 + 1階層下のサブフォルダまで（既定）
  N  = N階層下まで
  -1 = 無制限

安全側の決めごと:
  - 隠しファイル・隠しフォルダ（名前が '.' で始まる）は対象外
  - シンボリックリンクは辿らない（ファイル・フォルダとも対象外。
    リンク先が input/ 内にある場合の二重取り込みと無限ループを避ける）
"""
import os

SUPPORTED_EXTENSIONS = (".pdf", ".pptx", ".md", ".adoc")
DEFAULT_INPUT_DEPTH = 1


def validate_input_depth(value):
    """input_depth を検証して int で返す。不正なら ValueError。"""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"input_depth must be an integer >= -1, got {value!r}")
    try:
        depth = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"input_depth must be an integer >= -1, got {value!r}")
    if isinstance(value, float) and value != depth:
        raise ValueError(f"input_depth must be an integer >= -1, got {value!r}")
    if depth < -1:
        raise ValueError(f"input_depth must be >= -1, got {depth}")
    return depth


def collect_files(root, depth=DEFAULT_INPUT_DEPTH, extensions=SUPPORTED_EXTENSIONS):
    """root 配下の対象ファイルを depth まで列挙し、ソートして返す。

    depth は「root から何階層下のフォルダまで入るか」。
    root 直下のファイルは depth=0 でも含まれる。
    """
    depth = validate_input_depth(depth)
    exts = tuple(e.lower() for e in extensions)
    found = []
    if not os.path.isdir(root):
        return found
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root)
        dir_depth = 0 if rel_dir == "." else rel_dir.count(os.sep) + 1
        # 隠しフォルダとシンボリックリンクのフォルダには入らない。
        # depth 上限に達したフォルダからも先へ進まない。
        dirnames[:] = sorted(
            d for d in dirnames
            if not d.startswith(".")
            and not os.path.islink(os.path.join(dirpath, d))
            and (depth < 0 or dir_depth < depth)
        )
        for name in filenames:
            if name.startswith("."):
                continue
            if not name.lower().endswith(exts):
                continue
            path = os.path.join(dirpath, name)
            if os.path.islink(path):
                continue
            found.append(os.path.normpath(path))
    return sorted(found)


def relative_posix(path, start):
    """start からの相対パスを '/' 区切りに正規化して返す（Windowsでも同じ表記）。"""
    return os.path.relpath(path, start).replace(os.sep, "/")


def is_within(path, root):
    """path が root 配下（root 自身は除く）にあるか。"""
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    return rel != "." and not rel.startswith(".." + os.sep) and rel != ".."
