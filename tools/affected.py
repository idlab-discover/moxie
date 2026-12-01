"""Select the Mojo programs a change can affect, from their import graphs.

A program is affected when it, or any file it transitively imports, changed.
Imports are followed exactly as written: `from moxie.a.b import x` reaches
`moxie/a/b.mojo` (or `moxie/a/b/__init__.mojo`, plus `moxie/a/b/x.mojo` when
`x` is a submodule). Mojo does not load a package's `__init__.mojo` when a
submodule is imported directly, so the closure stays narrow.

Changed source files map to the assembled namespace through the root
`DEPENDENCIES.json` (`builds/deps/moxie/...` is a copy of the declaring
project's file). Changes that can alter every build select everything:
the toolchain lock, the root manifest and the assembler.
"""
from __future__ import annotations

import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / 'builds/deps'
# Any change here can alter every compiled program.
GLOBAL = ('pixi.toml', 'pixi.lock', 'DEPENDENCIES.json', 'shared/assembly/tools/')
_FROM = re.compile(r'^[ \t]*from[ \t]+(\.*[\w.]*)[ \t]+import[ \t]+(\([^)]*\)|[^\n#]+)', re.M)
_IMPORT = re.compile(r'^[ \t]*import[ \t]+([\w.]+(?:[ \t]+as[ \t]+\w+)?(?:[ \t]*,[ \t]*[\w.]+(?:[ \t]+as[ \t]+\w+)?)*)', re.M)


def changed_files(base: str = 'HEAD') -> list[str]:
    """Repo-relative paths changed against `base`, staged or not, plus untracked."""
    def git(*args: str) -> list[str]:
        out = subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return [line for line in out.splitlines() if line]
    return sorted(set(git('diff', '--name-only', base)) | set(git('ls-files', '--others', '--exclude-standard')))


def is_global(paths: list[str]) -> bool:
    return any(p.startswith(g) if g.endswith('/') else p == g for p in paths for g in GLOBAL)


@lru_cache(maxsize=1)
def _manifest() -> tuple[dict[str, Path], dict[str, str]]:
    """Map source files to assembled module files, and module names to sources."""
    lock = json.loads((ROOT / 'DEPENDENCIES.json').read_text())
    to_deps: dict[str, Path] = {}
    by_module: dict[str, str] = {}
    for project in lock['projects']:
        base = (ROOT / project['path']).resolve()
        for name, spec in project['modules'].items():
            source = (base / spec['file']).resolve()
            rel = source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else str(source)
            to_deps[rel] = DEPS / (name.replace('.', '/') + '.mojo')
            by_module[name] = rel
    return to_deps, by_module


def changed_nodes(paths: list[str]) -> tuple[set[Path], set[str]]:
    """Graph nodes for changed Mojo files, and dotted names of deleted modules."""
    to_deps, _ = _manifest()
    nodes: set[Path] = set()
    deleted: set[str] = set()
    for rel in paths:
        if not rel.endswith('.mojo'):
            continue
        if rel in to_deps:
            nodes.add(to_deps[rel])
        nodes.add((ROOT / rel).resolve())
        if not (ROOT / rel).exists() and '/src/' in '/' + rel:
            deleted.add(rel.split('src/', 1)[1][:-5].replace('/', '.'))
    return nodes, deleted


@lru_cache(maxsize=None)
def _imports(path: Path) -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
    """(module, ((name, alias), ...)) per import; `import X` has no names."""
    try:
        text = path.read_text(errors='replace')
    except OSError:
        return ()
    found = []
    for m in _FROM.finditer(text):
        items = re.sub(r'#[^\n]*', '', m.group(2)).strip('() \t\n').replace('\n', ' ').split(',')
        pairs = []
        for item in items:
            words = item.split()
            if words:
                pairs.append((words[0], words[-1] if len(words) == 3 and words[1] == 'as' else words[0]))
        found.append((m.group(1), tuple(pairs)))
    for m in _IMPORT.finditer(text):
        for item in m.group(1).split(','):
            found.append((item.split()[0], ()))
    return tuple(found)


@lru_cache(maxsize=None)
def _reexport_only(path: Path) -> bool:
    """True for an `__init__.mojo` made only of imports, comments and a docstring."""
    if path.name != '__init__.mojo':
        return False
    text = path.read_text(errors='replace')
    text = re.sub(r'^\s*("""|\'\'\')(?:.|\n)*?\1', '', text)
    text = _FROM.sub('', text)
    text = _IMPORT.sub('', text)
    text = re.sub(r'#[^\n]*', '', text)
    return not text.strip()


def _module_files(base: Path, parts: list[str]) -> list[Path]:
    target = base.joinpath(*parts) if parts else base
    return [c for c in ((target.with_suffix('.mojo') if parts else None), target / '__init__.mojo') if c and c.is_file()]


Edge = tuple[Path, frozenset[str] | None]


def _resolve(path: Path, module: str, names: tuple[tuple[str, str], ...], includes: tuple[Path, ...]) -> list[Edge]:
    """Files an import reaches; a package `__init__` carries the requested names."""
    if module.startswith('.'):
        dots = len(module) - len(module.lstrip('.'))
        base = path.parent
        for _ in range(dots - 1):
            base = base.parent
        roots, parts = (base,), [p for p in module.lstrip('.').split('.') if p]
    else:
        roots, parts = includes, module.split('.')
    wanted = frozenset(n for n, _ in names) if names and all(n != '*' for n, _ in names) else None
    for root in roots:
        files = _module_files(root, parts)
        if files:
            edges: list[Edge] = [(f.resolve(), wanted if f.name == '__init__.mojo' else None) for f in files]
            for name, _ in names:               # `from pkg import submodule`
                edges += [(f.resolve(), None) for f in _module_files(root, parts + [name])]
            return edges
    return []


class Graph:
    """Transitive import closures; namespace files resolve only inside `builds/deps`.

    Reaching a pure re-export `__init__.mojo` with `from pkg import a, b` follows
    only the lines that provide `a` and `b`; whole-module imports follow all.
    """

    def __init__(self) -> None:
        self._memo: dict[Path, tuple[frozenset[Path], frozenset[str]]] = {}

    def _walk(self, start: Path, includes: tuple[Path, ...]) -> tuple[set[Path], set[str]]:
        seen: set[Path] = set()
        visited: set[Edge] = set()
        names: set[str] = set()
        root = start.resolve()
        stack: list[Edge] = [(root, None)]
        while stack:
            node, wanted = stack.pop()
            if (node, wanted) in visited:
                continue
            visited.add((node, wanted))
            filtered = wanted is not None and _reexport_only(node)
            if not filtered and node != root and node in self._memo:
                seen |= self._memo[node][0]
                names |= self._memo[node][1]
                continue
            seen.add(node)
            incl = (DEPS,) if node.is_relative_to(DEPS) else includes
            for module, imported in _imports(node):
                if filtered:
                    imported = tuple(p for p in imported if p[1] in wanted)
                    if not imported:
                        continue
                bare = module.lstrip('.')
                names.add(bare)
                names.update(f'{bare}.{n}' for n, _ in imported)
                stack.extend(_resolve(node, module, imported, incl))
        return seen, names

    def closure(self, program: Path, includes: list[str]) -> tuple[frozenset[Path], frozenset[str]]:
        incl = tuple(Path(includes[i + 1]) for i in range(0, len(includes), 2))
        seen, names = self._walk(program, incl)
        return frozenset(seen), frozenset(names)

    def prime(self) -> None:
        """Memoize full closures of namespace modules (shared by all programs)."""
        if not DEPS.is_dir():
            return
        for path in sorted(DEPS.rglob('*.mojo')):
            node = path.resolve()
            if node not in self._memo and not _reexport_only(node):
                seen, names = self._walk(node, (DEPS,))
                self._memo[node] = (frozenset(seen), frozenset(names))

    def hit(self, program: Path, includes: list[str], nodes: set[Path], deleted: set[str]) -> bool:
        if program.resolve() in nodes:
            return True
        seen, names = self.closure(program, includes)
        return bool(seen & nodes) or any(n == d or n.startswith(d + '.') for n in names for d in deleted)
