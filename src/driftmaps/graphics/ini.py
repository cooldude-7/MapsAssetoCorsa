"""CSP config files: a writer, a reader that follows CSP's rules, and a checker.

CSP silently ignores a section or key it does not know, so a typo would cost the user an
evening. `check` therefore reads the finished text back the way CSP does and compares every
section and key with `SCHEMA`, which holds only names from CSP's public documentation
(https://cup.acstuff.club/docs/csp, the same text as the official wiki).

Reading rules (from those pages): `;` starts a comment outside quotes; `[NAME_...]` sections
and `KEY_... =` keys number themselves; commas separate list items unless quoted; `?` in a name
filter stands for any characters; `(|in=out|in=out|)` is an inline lookup table; a condition can
be an expression over inputs and conditions defined before it.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

DOCS = "https://cup.acstuff.club/docs/csp"


@dataclass
class Section:
    """One section: `name` as CSP numbers it, `kind` without the number, and its keys."""

    name: str
    kind: str
    values: dict[str, str] = field(default_factory=dict)
    line: int = 0

    def get(self, key: str, default: str = "") -> str:
        return self.values.get(key, default)

    def list(self, key: str) -> list[str]:
        return split_list(self.values.get(key, ""))

    def floats(self, key: str) -> list[float]:
        return [float(v) for v in self.list(key)]


# --------------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------------


def number(x: float) -> str:
    """A short decimal number (never an exponent)."""
    text = f"{float(x):.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def value(v: object) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int | float):
        return number(v)
    if isinstance(v, str):
        return v
    if isinstance(v, Iterable):
        return ", ".join(value(x) for x in v)
    raise TypeError(f"cannot write {v!r}")


class Writer:
    """Builds the text of a config, section by section."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def comment(self, text: str) -> None:
        if self.lines and self.lines[-1]:
            self.lines.append("")
        self.lines += [f"; {line}" for line in text.splitlines()]

    def include(self, file: str) -> None:
        self.lines += ["", f"[INCLUDE: {file}]"]

    def section(self, name: str, keys: Mapping[str, object] | Sequence[tuple[str, object]]) -> None:
        if self.lines and self.lines[-1] and not self.lines[-1].startswith(";"):
            self.lines.append("")
        self.lines.append(f"[{name}]")
        items = keys.items() if isinstance(keys, Mapping) else keys
        self.lines += [f"{k} = {value(v)}" for k, v in items]

    def text(self) -> str:
        return "\n".join(self.lines).strip("\n") + "\n"


# --------------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------------


def _strip_comment(line: str) -> str:
    quote = ""
    for i, c in enumerate(line):
        if quote:
            quote = "" if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c == ";":
            return line[:i]
    return line


def split_list(text: str) -> list[str]:
    """The items of a value: commas split it, except inside quotes; quotes are removed."""
    out, item, quote, quoted = [], "", "", False
    for c in text:
        if quote:
            if c == quote:
                quote = ""
            else:
                item += c
        elif c in "'\"":
            quote, quoted = c, True
        elif c == ",":
            out.append((item.strip(), quoted))
            item, quoted = "", False
        else:
            item += c
    out.append((item.strip(), quoted))
    return [s for s, q in out if s or q]


class ConfigError(ValueError):
    """A config CSP could not read the way it was meant."""


def parse(text: str) -> list[Section]:
    """The sections of a config in order, `...` already numbered. Raises `ConfigError` for a
    line that is neither a section, a key nor a comment, for unbalanced quotes, and for a
    section or key given twice (CSP would keep only one of them)."""
    sections: list[Section] = []
    counts: dict[str, int] = {}
    seen: set[str] = set()
    current: Section | None = None
    key_counts: dict[str, int] = {}
    for no, raw in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        line = _strip_comment(raw).strip()
        if not line:
            continue
        if line.count("'") % 2 or line.count('"') % 2:
            raise ConfigError(f"line {no}: unbalanced quotes: {raw.strip()}")
        if line.startswith("["):
            if not line.endswith("]") or line.count("[") != 1 or line.count("]") != 1:
                raise ConfigError(f"line {no}: bad section: {raw.strip()}")
            name = line[1:-1].strip()
            kind = name
            if name.endswith("_..."):
                kind = name[:-4]
                n = counts.get(kind, 0)
                counts[kind] = n + 1
                name = f"{kind}_{n}"
            elif name.startswith(("INCLUDE:", "Material_")):
                kind = name  # template and include sections may repeat
                n = counts.get(kind, 0)
                counts[kind] = n + 1
                name = f"{kind}#{n}"
            if name in seen:
                raise ConfigError(f"line {no}: section [{name}] appears twice")
            seen.add(name)
            current = Section(name, kind, line=no)
            key_counts = {}
            sections.append(current)
            continue
        key, eq, val = line.partition("=")
        key = key.strip()
        if not eq or not re.fullmatch(r"[A-Za-z0-9_.]+", key):
            raise ConfigError(f"line {no}: not a key = value line: {raw.strip()}")
        if current is None:
            raise ConfigError(f"line {no}: key outside a section: {raw.strip()}")
        if key.endswith("_..."):
            stem = key[:-4]
            n = key_counts.get(stem, 0)
            key_counts[stem] = n + 1
            key = f"{stem}_{n}"
        if key in current.values:
            raise ConfigError(f"line {no}: {key} appears twice in [{current.name}]")
        current.values[key] = val.strip()
    return sections


# --------------------------------------------------------------------------------------------
# Lookup tables, expressions, name filters
# --------------------------------------------------------------------------------------------


def parse_lut(text: str) -> list[tuple[float, float]]:
    """The points of an inline `(|in=out|in=out|)` table."""
    m = re.fullmatch(r"\(\s*\|(.*)\|\s*\)", text.strip())
    if not m:
        raise ConfigError(f"not a lookup table: {text}")
    points = []
    for part in m.group(1).split("|"):
        a, eq, b = part.partition("=")
        if not eq:
            raise ConfigError(f"bad lookup point {part!r} in {text}")
        points.append((float(a), float(b)))
    if len(points) < 2 or any(q[0] < p[0] for p, q in zip(points, points[1:], strict=False)):
        raise ConfigError(f"lookup inputs must rise: {text}")
    return points


def lut(points: Sequence[tuple[float, float]], x: float) -> float:
    """The table's value at x: straight lines between points, the end values outside."""
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        if x < x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


# The functions and inputs of the "Conditions" page used here (it lists more).
FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs, "ceil": math.ceil, "floor": math.floor, "max": max, "min": min,
    "saturate": lambda x: min(1.0, max(0.0, x)),
    "clamp": lambda x, a, b: min(b, max(a, x)),
    "step": lambda x, y: 1.0 if y >= x else 0.0,
}  # fmt: skip
INPUTS = frozenset({
    "TIME", "TIME_SMOOTH", "SUN", "YEAR_PROGRESS", "YEAR_DAY", "WEEK_DAY", "AMBIENT", "FOG",
    "RAIN", "RAIN_WETNESS", "RAIN_WATER", "ONE", "ZERO",
})  # fmt: skip
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv}  # fmt: skip


def evaluate(expr: str, names: Mapping[str, float]) -> float:
    """The value of a condition expression; `ConfigError` for an unknown name or function."""

    def run(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return run(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise ConfigError(f"unknown input {node.id!r} in {expr!r}")
            return float(names[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](run(node.left), run(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -run(node.operand)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = FUNCTIONS.get(node.func.id)
            if fn is None:
                raise ConfigError(f"unknown function {node.func.id!r} in {expr!r}")
            return float(fn(*(run(a) for a in node.args)))
        raise ConfigError(f"cannot read expression {expr!r}")

    try:
        return run(ast.parse(expr.strip(), mode="eval"))
    except SyntaxError:
        raise ConfigError(f"cannot read expression {expr!r}") from None


def conditions(sections: Sequence[Section], inputs: Mapping[str, float]) -> dict[str, float]:
    """Every condition's value for the given inputs (TIME_SMOOTH, SUN ...), in file order as
    CSP does; lags are ignored."""
    values = dict.fromkeys(INPUTS, 0.0) | {"ONE": 1.0} | dict(inputs)
    out: dict[str, float] = {}
    for s in sections:
        if s.kind != "CONDITION":
            continue
        name, items = s.get("NAME"), s.list("INPUT")
        if not name or len(items) != 1:
            raise ConfigError(f"[{s.name}] needs one NAME and one INPUT")
        x = evaluate(items[0], values)
        if "LUT" in s.values:
            x = lut(parse_lut(s.get("LUT")), x)
        values[name] = out[name] = x
    return out


def matches(pattern: str, name: str) -> bool:
    """CSP's plain name filter: `?` is any run of characters."""
    rx = ".*".join(re.escape(p) for p in pattern.split("?"))
    return re.fullmatch(rx, name) is not None


# --------------------------------------------------------------------------------------------
# The documented names
# --------------------------------------------------------------------------------------------

_GRASS_SHAPE = ("MASK_MAIN_THRESHOLD", "MASK_RED_THRESHOLD", "MASK_MIN_LUMINANCE",
                "MASK_MAX_LUMINANCE", "SHAPE_SIZE", "SHAPE_TIDY", "SHAPE_CUT", "SHAPE_WIDTH",
                "TRIM_PERIOD")  # fmt: skip
_TARGETS = ("MATERIALS", "MESHES")
_LIGHT = ("ACTIVE", "DESCRIPTION", r"POSITION_\d+", r"DIRECTION_\d+", "MESHES", "MATERIALS",
          "OFFSET", "DIRECTION", "SPOT", "SPOT_SHARPNESS", "RANGE", "RANGE_GRADIENT_OFFSET",
          "COLOR", "SPECULAR_MULT", "SINGLE_FREQUENCY", "DIFFUSE_CONCENTRATION", "CONDITION",
          "CONDITION_OFFSET", "FADE_AT", "FADE_SMOOTH", "VOLUMETRIC_LIGHT", "LONG_SPECULAR",
          "SKIP_LIGHT_MAP", "DISABLE_WITH_BOUNCED_LIGHT", "SHADOWS", "SHADOWS_STATIC",
          "SHADOWS_HALF_RESOLUTION", "CLUSTER_THRESHOLD")  # fmt: skip

# Section kind -> (documentation page, allowed keys as regular expressions).
SCHEMA: dict[str, tuple[str, tuple[str, ...]]] = {
    "BASIC": ("tracks/general-options", ("IGNORE_OTHER_CONFIGS", "SUPPORTS_WIND")),
    "GRASS_FX": ("tracks/grass-fx", (
        "GRASS_MATERIALS", "GRASS_MESHES", "OCCLUDING_MATERIALS", "OCCLUDING_MESHES",
        "ORIGINAL_GRASS_MATERIALS", "MASK_BLUR", *_GRASS_SHAPE)),
    "GRASS_FX_CONFIGURATION_A": ("tracks/grass-fx", _GRASS_SHAPE),
    "GRASS_FX_CONFIGURATION_B": ("tracks/grass-fx", _GRASS_SHAPE),
    "GRASS_FX_CONFIGURATION_C": ("tracks/grass-fx", _GRASS_SHAPE),
    "GRASS_FX_CONFIGURATION_D": ("tracks/grass-fx", _GRASS_SHAPE),
    "GRASS_FX_ADJUSTMENT": ("tracks/grass-fx", (*_TARGETS, "MAP")),
    "EXTRA_FX": ("general/extra-fx-flags", ("FORCE_GRASSFX_GBUFFER_PASS",)),
    "RAIN_FX": ("tracks/rainfx", tuple(
        f"{k}_{t}" for k in ("PUDDLES", "SOAKING", "SMOOTH", "ROUGH", "LINES") for t in _TARGETS)),
    "TRACK_OCCLUDER_BOX": ("tracks/rainfx", ("DESCRIPTION", r"POINT_[0-3]")),
    "CONDITION": ("tracks/conditions", (
        "NAME", "INPUT", "LUT", "LAG", "LAG_DELAY_ON", "LAG_DELAY_OFF")),
    "LIGHT_SERIES": ("tracks/lights", _LIGHT),
    "MATERIAL_ADJUSTMENT": ("tracks/examples", (
        *_TARGETS, "CONDITION", r"KEY_\d+", r"VALUE_\d+", r"VALUE_\d+_OFF")),
    "SHADER_REPLACEMENT": ("general/shader-replacements", (
        "ACTIVE", *_TARGETS, "SHADER", r"PROP_\d+", r"RESOURCE_\d+", r"RESOURCE_FILE_\d+",
        r"RESOURCE_TEXTURE_\d+", r"RESOURCE_COLOR_\d+", "FILL_MISSING_TEXTURES",
        r"MATERIAL_FLAG_\d+")),
    "EXTRA_FX_EMISSIVE": ("general/extra-fx-emissive", (
        *_TARGETS, "RANGE", "COLOR", "SAMPLES_LIMIT", "COVERAGE")),
    "LIGHT_POLLUTION": ("tracks/miscellaneous-options", (
        "RELATIVE_POSITION", "RADIUS_KM", "DENSITY", "COLOR")),
    "LOCAL_CUBEMAP": ("tracks/local-cubemaps", (*_TARGETS, "POSITION", "LOW_RESOLUTION")),
    "INCLUDE: common/materials_track.ini": ("tracks/distant-emissives", ()),
    "Material_DistantEmissive": ("tracks/distant-emissives", (
        "Meshes", "UseAlpha", "UseEmissiveTexture", "BrightnessMult", "DotMaxDistance")),
    "Material_Water": ("tracks/water-shader", ("Materials", "Type")),
}  # fmt: skip

# Shaders, their properties and texture slots used here, with where each name comes from:
# "csp" = CSP's documentation, "kunos" = docs/research/ac_format.md §5 (Kunos shader table).
SHADERS = {
    "ksPerPixelNM": "csp", "ksPerPixelMultiMap": "csp", "ksPerPixelMultiMap_emissive": "csp",
    "ksPerPixelReflection": "csp",
}  # fmt: skip
PROPERTIES = {
    "ksAmbient": "csp", "ksDiffuse": "csp", "ksSpecular": "kunos", "ksSpecularEXP": "csp",
    "ksEmissive": "csp", "ksAlphaRef": "csp", "fresnelC": "kunos", "fresnelEXP": "kunos",
    "fresnelMaxLevel": "kunos", "isAdditive": "kunos", "nmObjectSpace": "kunos",
    "useDetail": "kunos", "detailUVMultiplier": "kunos", "extBounceBack": "csp",
    "extColoredReflection": "csp", "emSkipDiffuseMap": "csp", "emAlphaFromDiffuse": "csp",
    "emChannelsMode": "csp",
}  # fmt: skip
SLOTS = {"txDiffuse": "csp", "txNormal": "csp", "txMaps": "csp", "txEmissive": "csp"}
# extBounceBack works in these shaders only (general/shader-replacements).
BOUNCE_BACK_SHADERS = frozenset({
    "ksPerPixelMultiMap", "ksPerPixelMultiMap_emissive", "ksPerPixelNM", "ksPerPixelReflection",
})  # fmt: skip


@dataclass
class Names:
    """What the track really has: KN5 material and mesh names, files next to the config."""

    materials: frozenset[str]
    meshes: frozenset[str]
    files: frozenset[str] = frozenset()


_FILTER_KEYS = re.compile(r"(?:[A-Z_]+_)?(MATERIALS|MESHES)$", re.I)


def check(text: str, names: Names | None = None) -> list[str]:
    """Everything wrong with a config, in plain words (empty: fine). `names`: also check that
    every material, mesh and texture file it mentions exists in the built track."""
    try:
        sections = parse(text)
    except ConfigError as e:
        return [str(e)]
    out: list[str] = []
    for s in sections:
        entry = SCHEMA.get(s.kind)
        if entry is None:
            out.append(f"line {s.line}: unknown section [{s.kind}]")
            continue
        for key, val in s.values.items():
            where = f"[{s.name}] {key}"
            if not any(re.fullmatch(rx, key) for rx in entry[1]):
                out.append(f"{where}: unknown key (see {DOCS}/{entry[0]})")
                continue
            if not val:
                out.append(f"{where}: empty value")
            m = _FILTER_KEYS.search(key)
            if m and names is not None:
                known = names.materials if m.group(1).upper() == "MATERIALS" else names.meshes
                for item in split_list(val):
                    if not any(matches(item, n) for n in known):
                        out.append(f"{where}: nothing in the track is called {item!r}")
            if key.startswith("RESOURCE_FILE_") and names is not None and val not in names.files:
                out.append(f"{where}: no file {val!r} next to the config")
            if key == "LUT":
                try:
                    parse_lut(val)
                except (ConfigError, ValueError) as e:
                    out.append(f"{where}: {e}")
        if s.kind == "SHADER_REPLACEMENT":
            out += _check_shader(s)
        if s.kind == "MATERIAL_ADJUSTMENT":
            for key, val in s.values.items():
                if re.fullmatch(r"KEY_\d+", key):
                    if val not in PROPERTIES:
                        out.append(f"[{s.name}] {key}: unknown material property {val!r}")
                    if f"VALUE_{key[4:]}" not in s.values:
                        out.append(f"[{s.name}] {key}: no matching value")
        if s.kind == "LIGHT_SERIES":
            n = sum(1 for k in s.values if k.startswith("POSITION_"))
            if [k for k in range(n) if f"POSITION_{k}" not in s.values] or not n:
                out.append(f"[{s.name}]: light positions must count up from 0")
            for key in s.values:
                if key.startswith(("POSITION_", "DIRECTION", "COLOR", "RANGE", "SPOT", "FADE")):
                    out += _numbers(s, key)
    try:
        known_conditions = conditions(sections, {})
        for s in sections:
            if s.kind != "CONDITION" and "CONDITION" in s.values:
                for item in s.list("CONDITION"):
                    evaluate(item, dict.fromkeys(INPUTS, 0.0) | known_conditions)
    except (ConfigError, ValueError, TypeError) as e:
        out.append(str(e))
    return out


def _numbers(s: Section, key: str) -> list[str]:
    try:
        ok = all(math.isfinite(v) for v in s.floats(key)) and bool(s.floats(key))
    except ValueError:
        ok = False
    want = 3 if key.startswith(("POSITION_", "DIRECTION")) else None
    if ok and (want is None or len(s.floats(key)) == want):
        return []
    return [f"[{s.name}] {key}: bad numbers {s.values[key]!r}"]


def _check_shader(s: Section) -> list[str]:
    out = []
    shader = s.get("SHADER")
    if shader and shader not in SHADERS:
        out.append(f"[{s.name}] SHADER: unknown shader {shader!r}")
    for key, val in s.values.items():
        if key.startswith("PROP_"):
            prop, *nums = split_list(val)
            if prop not in PROPERTIES:
                out.append(f"[{s.name}] {key}: unknown property {prop!r}")
            if prop == "extBounceBack" and shader not in BOUNCE_BACK_SHADERS:
                out.append(f"[{s.name}] {key}: {shader or 'this shader'} has no extBounceBack")
            try:
                ok = bool(nums) and all(math.isfinite(float(n)) for n in nums)
            except ValueError:
                ok = False
            if not ok:
                out.append(f"[{s.name}] {key}: bad numbers {val!r}")
        elif re.fullmatch(r"RESOURCE_\d+", key):
            n = key[9:]
            if val not in SLOTS:
                out.append(f"[{s.name}] {key}: unknown texture slot {val!r}")
            if not any(f"RESOURCE_{t}_{n}" in s.values for t in ("FILE", "TEXTURE", "COLOR")):
                out.append(f"[{s.name}] {key}: no texture given for the slot")
        elif re.fullmatch(r"RESOURCE_(FILE|TEXTURE|COLOR)_\d+", key):
            if f"RESOURCE_{key.rsplit('_', 1)[1]}" not in s.values:
                out.append(f"[{s.name}] {key}: no slot given for the texture")
    return out
