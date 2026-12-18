"""Generate the API reference pages from the docstrings of Giulia's public interfaces.

Runs before every build (see package.json), so the reference follows the code. It parses the
source with the standard library's ast module: nothing is imported, no simulator dependency is needed.

Usage: python3 scripts/gen_api.py   (from website/)
"""
import ast
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

WEBSITE = Path(__file__).resolve().parent.parent
REPO = WEBSITE.parent
OUT = WEBSITE / "src" / "content" / "docs" / "api"
SOURCE_URL = "https://github.com/giulia-open-lab/OpenGiuliaSLS/blob/main"


@dataclass
class Page:
    slug: str
    title: str
    path: str  # source file, relative to the repository root
    names: list[str]  # classes and functions to document, in this order
    intro: str


PAGES = [
    Page("giulia", "Giulia", "giulia/presets/g_standard_preset.py", ["Giulia"],
         "The simulator object. Both presets, `GiuliaStd` here and `GiuliaMfl` in "
         "`giulia/presets/g_multi_frequency_layer_preset.py`, expose the same constructor and methods; "
         "[Initialization](/reference/initialization/) and [Processing and events](/reference/processing/) describe them."),
    Page("saveable", "Saveable", "giulia/outputs/saveable.py", ["Saveable"],
         "The base class through which a module exposes its variables, and the registry that collects them. "
         "See [Output and SaveAble](/reference/output/)."),
    Page("monitor", "Monitor", "giulia/outputs/monitor.py", ["Monitor"],
         "Reads exposed quantities on a background thread while a simulation runs."),
    Page("output-reader", "OutputReader", "giulia/outputs/read_outputs.py", ["OutputReader", "is_index_column"],
         "Lists and reads the Parquet datasets a run wrote, in either layout."),
    Page("episode-performance", "Episode_Performance", "giulia/outputs/save_episode_performance.py", ["Episode_Performance"],
         "Accumulates the collected values episode by episode and writes them in the enabled formats."),
    Page("input-config", "InputConfig", "giulia/inputs/input_config.py", ["InputConfig"],
         "Loads `config.yml` and resolves the entry point. See [Configuration](/reference/configuration/)."),
    Page("dedalo", "Dedalo", "dedalo/dedalo.py", ["Dedalo"],
         "The abstract base class of every Dedalo realization. See [Dedalo](/reference/dedalo/)."),
    Page("event-engine", "EventDrivenSimulation", "giulia/event_driven/eventDriven.py", ["EventDrivenSimulation"],
         "The event-driven engine the presets register their modules with. "
         "See [Processing and events](/reference/processing/#the-rescheduling-rule)."),
]


SECTION = re.compile(r"^(\s*)(Args|Arguments|Parameters|Returns|Return|Raises|Yields|Examples?|Notes?|Attributes):\s*$")


def escape(text: str) -> str:
    """Docstring text as Markdown: the docstrings use Markdown already; only HTML characters are escaped."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def docstring_block(doc: str | None) -> str:
    """The docstring as Markdown. Section titles (Args:, Returns:) become bold labels, and their
    indented bodies stay indented, so Markdown keeps them as preformatted parameter lists."""
    if not doc:
        return "_No docstring._\n"
    lines = []
    for line in escape(doc.strip()).splitlines():
        m = SECTION.match(line)
        lines.append(f"**{m.group(2)}**\n" if m else line)
    return "\n".join(lines) + "\n"


def heading(name: str) -> str:
    """A name in a Markdown heading: underscores escaped, so __init__ is not read as bold."""
    return name.replace("_", "\\_")


def signature(fn: ast.FunctionDef, owner: str | None) -> str:
    args = ast.unparse(fn.args)
    returns = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    name = owner if fn.name == "__init__" and owner else fn.name
    return f"{name}({args}){returns}"


def is_public(fn: ast.FunctionDef) -> bool:
    return fn.name == "__init__" or not fn.name.startswith("_")


def is_property(fn: ast.FunctionDef) -> bool:
    return any(isinstance(d, ast.Name) and d.id == "property" for d in fn.decorator_list)


def source_link(path: str, line: int) -> str:
    return f"[source]({SOURCE_URL}/{path}#L{line})"


def render_class(node: ast.ClassDef, path: str) -> str:
    bases = ", ".join(ast.unparse(b) for b in node.bases)
    md = f"## {heading(node.name)}\n\n" + (f"Inherits from `{bases}`. " if bases else "") + source_link(path, node.lineno) + "\n\n"
    md += docstring_block(ast.get_docstring(node)) + "\n"
    for fn in node.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not is_public(fn):
            continue
        kind = "property" if is_property(fn) else "method"
        md += f"### {heading(fn.name)}{'' if kind == 'property' else '()'}\n\n"
        md += f"```python\n{'@property' + chr(10) if kind == 'property' else ''}def {signature(fn, None)}\n```\n\n"
        md += docstring_block(ast.get_docstring(fn)) + "\n" + source_link(path, fn.lineno) + "\n\n"
    return md


def render_function(node: ast.FunctionDef, path: str) -> str:
    md = f"## {heading(node.name)}()\n\n```python\ndef {signature(node, None)}\n```\n\n"
    return md + docstring_block(ast.get_docstring(node)) + "\n" + source_link(path, node.lineno) + "\n\n"


def render_page(page: Page, order: int) -> str:
    source = (REPO / page.path).read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    found = {n.name: n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    missing = [name for name in page.names if name not in found]
    if missing:
        raise SystemExit(f"{page.path}: {missing} not found; update PAGES in scripts/gen_api.py")
    module = page.path.removesuffix(".py").replace("/", ".")
    md = (
        f"---\ntitle: '{page.title}'\ndescription: 'API of {page.title}, generated from the docstrings of {module}.'\n"
        f"editUrl: false\nsidebar:\n  order: {order}\n---\n\n"
        f"{page.intro}\n\nModule `{module}`, generated from the source at build time.\n\n"
    )
    for name in page.names:
        node = found[name]
        md += render_class(node, page.path) if isinstance(node, ast.ClassDef) else render_function(node, page.path)
    return md


INDEX = """---
title: API reference
description: 'Signatures and docstrings of the classes a Giulia user programs against, generated from the code.'
editUrl: false
sidebar:
  order: 0
---

These pages are generated from the source code at every build of this site, so they follow the version on `main`:
the signature of each public method, its docstring, and a link to the line that defines it. They cover the
interfaces a user or an external program works with; the modelling modules are described in the
[reference manual](/reference/architecture/).

| Page | What it is |
| --- | --- |
"""


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    index = INDEX
    for order, page in enumerate(PAGES, start=1):
        (OUT / f"{page.slug}.md").write_text(render_page(page, order), encoding="utf-8")
        index += f"| [{page.title}](/api/{page.slug}/) | {page.intro.split('. ')[0].rstrip('.')}. |\n"
    (OUT / "index.md").write_text(index, encoding="utf-8")
    print(f"API reference: {len(PAGES)} pages written to {OUT.relative_to(WEBSITE)}")


if __name__ == "__main__":
    main()
