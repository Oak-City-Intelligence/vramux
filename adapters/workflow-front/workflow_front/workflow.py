"""A saved graph, turned into the API prompt the editor would queue for it.

A workflow server keeps two shapes of the same workflow: the graph its
editor saves (`nodes`, `links`, `groups`, subgraph `definitions`, each
node's `widgets_values` in widget order) and the prompt its `/prompt` route
runs (`{node_id: {class_type, inputs}}`). Only the editor converts one into
the other, and it needs a browser. This module does the same conversion from
the node definitions `/object_info` reports, following the editor's own
export step by step:

* widget values are matched to inputs the way the editor builds widgets —
  inputs in `input_order` (required, then optional), each widget input
  getting its widget, a seed-like INT or a `control_after_generate` input
  its hidden control widget after it, a media combo its upload button, a
  dynamic combo the widgets of its chosen option right after it — and
  assigned by position, as the editor assigns them on load;
* a link becomes `[origin_id, origin_slot]`, an input converted to a socket
  takes its link over its widget value, an unconnected one keeps the value;
* notes are dropped, reroutes and Set/Get pairs followed, a primitive node's
  value written into the widgets it feeds;
* a muted node (mode 2) is dropped with what it fed; a bypassed node (mode
  4) is dropped and what it fed is joined to its input of the matching type;
* subgraphs are flattened, inner nodes numbered `outer:inner` as the editor
  numbers them (an inner id already taken renumbered as it renumbers it on
  load), values set on the subgraph node passed to the inner widgets they
  stand for;
* the few custom-node scripts that reshape widgets on nodes in common use
  are followed where their result is certain (Video Helper Suite's format
  widgets and timestamps), and refused by name where it is not.

What cannot be converted exactly is refused with `Refused`, which names the
node: a node the server does not have, a widget kind this module does not
model, a text whose `{a|b}` choices the editor would draw at random, a
legacy group node, a graph whose links do not hold together. It never
guesses.

Editor settings are taken at their defaults (control after generate, float
rounding), as an editor with nothing changed would export.
"""

from __future__ import annotations

import datetime
import math
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Node modes, as saved.
ALWAYS, NEVER, BYPASS = 0, 2, 4

# The ids a subgraph's own input and output nodes have inside it.
SUBGRAPH_INPUT_ID, SUBGRAPH_OUTPUT_ID = -10, -20

# Nodes only the editor knows, which never reach the server.
NOTES = frozenset({"Note", "MarkdownNote"})
REROUTE = "Reroute"
PRIMITIVE = "PrimitiveNode"
# Set/Get pairs (KJNodes): a Get stands for whatever feeds the Set of its name.
SET_NODE, GET_NODE = "SetNode", "GetNode"
# A legacy group node's type: the name of one of the graph's own
# `extra.groupNodes` after this prefix, `/` for `>` in older saves.
GROUP_PREFIXES = ("workflow>", "workflow/")

# Classes whose widgets the editor's own scripts rework in ways not modelled
# here: refused rather than converted wrong.
REWORKED = frozenset({
    "Load3D", "Load3DAdvanced", "Load3DAnimation", "Preview3D", "Preview3DAnimation",
    "SaveGLB", "WebcamCapture", "CustomCombo",
    # Video Helper Suite: a counter widget its script adds, and a node its
    # script makes virtual.
    "VHS_BatchManager", "VHS_SelectLatest",
})

# Video Helper Suite saves its nodes' values by name ({name: value}) and
# restores them by name; a `format` combo that carries `formats` adds the
# chosen format's widgets right after itself.
VHS_PREFIX = "VHS_"
# Old names its script still reads a value under.
VHS_RENAMED = {"VHS_VideoCombine": {"save_output": "save_image"}}

# Save nodes whose `filename_prefix` the editor runs its %...% replacement on.
SAVE_NODES = frozenset({
    "SaveImage", "SaveImageAdvanced", "SaveSVGNode", "SaveVideo", "SaveAnimatedWEBP",
    "SaveWEBM", "SaveAudio", "SaveAudioMP3", "SaveAudioOpus", "SaveAudioAdvanced", "SaveGLB",
    "Save3DAdvanced", "SaveGaussianSplat", "SavePointCloud", "SaveAnimatedPNG", "CLIPSave",
    "VAESave", "ModelSave", "LoraSave", "SaveLatent",
    "VHS_VideoCombine",
})

# Widget kinds the editor has that this module does not model. An input of
# one of these types is refused.
UNMODELLED_WIDGETS = frozenset({
    "MARKDOWN", "COLOR", "BOUNDING_BOX", "CHART", "GALLERIA", "PAINTER", "COMPOSITOR",
    "TEXTAREA", "CURVE", "RANGE", "VIDEO_EDIT", "BOUNDING_BOXES", "COLORS", "AUDIO_RECORD",
    "WEBCAM", "LOAD_3D", "LOAD_3D_ANIMATION", "PREVIEW_3D", "PREVIEW_3D_ANIMATION",
})

# Audio nodes the editor gives a player (a widget it never saves or sends).
_AUDIO_UI = frozenset({"LoadAudio", "SaveAudio", "PreviewAudio", "SaveAudioMP3",
                       "SaveAudioOpus", "SaveAudioAdvanced"})

# Widgets the editor shows but neither saves nor sends.
_DISPLAY_ONLY = frozenset({"AUDIO_UI", "RESOLUTION_PREVIEW"})

_UNSET = object()   # a widget with no value: the editor leaves the key out


class Refused(ValueError):
    """The graph cannot be converted exactly. Names the node and why."""

    def __init__(self, node_id: Any, title: Optional[str], node_type: Optional[str],
                 reason: str) -> None:
        self.node_id = None if node_id is None else str(node_id)
        self.title = title
        self.node_type = node_type
        self.reason = reason
        where = f"node #{self.node_id}" if self.node_id is not None else "the workflow"
        if node_type:
            label = f"'{title}'" if title and title != node_type else ""
            where += f" {label} ({node_type})" if label else f" ({node_type})"
        super().__init__(f"{where}: {reason}")


class _Bad(Exception):
    """Raised below the node level; turned into `Refused` with the node named."""


def is_saved_workflow(body: Any) -> bool:
    """A saved editor graph, rather than an API prompt."""
    return isinstance(body, dict) and isinstance(body.get("nodes"), list) and "links" in body


# ---- widgets ---------------------------------------------------------------------


@dataclass
class Widget:
    name: str
    value: Any
    saved: bool = True        # takes a place in `widgets_values`
    sent: bool = True         # goes into the prompt
    kind: str = "plain"       # int, float, combo, dyncombo, string, ...
    spec: Dict[str, Any] = field(default_factory=dict)
    group: Optional[str] = None   # the dynamic combo whose option added it


def _options(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, (list, tuple)) and len(raw) > 1 and isinstance(raw[1], dict):
        return raw[1]
    return {}


def _spec(name: str, raw: Any, optional: bool) -> Dict[str, Any]:
    """An object_info input, in the editor's own terms (its V2 shape)."""
    if not isinstance(raw, (list, tuple)) or not raw:
        return {"name": name, "type": "UNKNOWN", "optional": optional, "opts": {}}
    opts = _options(raw)
    head = raw[0]
    if isinstance(head, list):
        return {"name": name, "type": "COMBO", "optional": optional, "opts": opts,
                "options": head}
    if head == "COMBO":
        return {"name": name, "type": "COMBO", "optional": optional, "opts": opts,
                "options": opts.get("options") or []}
    return {"name": name, "type": head if isinstance(head, str) else "UNKNOWN",
            "optional": optional, "opts": opts}


def _media_combo(raw: Any) -> bool:
    opts = _options(raw)
    if not any(opts.get(k) is True for k in ("image_upload", "video_upload",
                                             "animated_image_upload")):
        return False
    return isinstance(raw, (list, tuple)) and (isinstance(raw[0], list) or raw[0] == "COMBO")


def ordered_specs(class_type: str, definition: dict) -> Tuple[List[dict], List[dict]]:
    """The inputs in the order the editor builds them, and the editor's
    unordered view of them (`Object.values`), which its migrations use."""
    section = definition.get("input") or {}
    required = dict(section.get("required") or {})
    optional = dict(section.get("optional") or {})
    # What the editor's own scripts add to the definition before it builds.
    if class_type in _AUDIO_UI:
        required["audioUI"] = ["AUDIO_UI", {}]
    media = next((k for k, v in required.items() if _media_combo(v)), None)
    if media is not None:
        required["upload"] = ["IMAGEUPLOAD", {**_options(required[media]), "imageInputName": media}]
    audio = required.get("audio")
    if _options(audio).get("audio_upload") is True:
        required["upload"] = ["AUDIOUPLOAD", {}]
    specs: Dict[str, dict] = {}
    for name, raw in required.items():
        specs[name] = _spec(name, raw, False)
    for name, raw in optional.items():
        specs[name] = _spec(name, raw, True)
    flat = list(specs.values())
    order = definition.get("input_order")
    if not isinstance(order, dict):
        return flat, flat
    out = []
    for name in order.get("required") or []:
        if name in specs and not specs[name]["optional"]:
            out.append(specs[name])
    for name in order.get("optional") or []:
        if name in specs and specs[name]["optional"]:
            out.append(specs[name])
    placed = {s["name"] for s in out}
    out += [s for s in flat if s["name"] not in placed]
    return out, flat


def _control_name(opts: Dict[str, Any], default: str) -> str:
    if isinstance(opts.get(default), str):
        return opts[default]
    if opts.get("control_prefix"):
        return f"{opts['control_prefix']} {default}"
    return default


def _control(opts: Dict[str, Any], default: str, combo: bool) -> List[Widget]:
    """The hidden widgets after a value the editor can change between runs:
    saved, never sent."""
    out = [Widget(_control_name(opts, "control_after_generate"), default, sent=False,
                  kind="control")]
    if combo:
        out.append(Widget(_control_name(opts, "control_filter_list"), "", sent=False,
                          kind="control"))
    return out


def _is_widget_type(kind: str) -> bool:
    return kind in ("INT", "FLOAT", "BOOLEAN", "STRING", "COMBO", "IMAGEUPLOAD", "AUDIOUPLOAD",
                    "AUDIO_UI", "RESOLUTION_PREVIEW", "IMAGECOMPARE",
                    "COMFY_DYNAMICCOMBO_V3", "VHSTIMESTAMP") or kind in UNMODELLED_WIDGETS


def make_widgets(spec: dict) -> List[Widget]:
    """The widgets the editor adds for one input, in order. [] for a socket."""
    opts = spec["opts"]
    kind = opts.get("widgetType") or spec["type"]
    name = spec["name"]
    if opts.get("forceInput"):
        return []
    if kind in UNMODELLED_WIDGETS:
        raise _Bad(f"input '{name}' has a widget of type {kind}, which this converter does "
                   f"not model")
    if opts.get("widgetType") and not _is_widget_type(kind):
        # A widget type a custom node's script registers: its value and how
        # it is sent are that script's.
        raise _Bad(f"input '{name}' has a widget of type {kind}, which a custom script "
                   f"registers and this converter does not model")
    if kind == "VHSTIMESTAMP":
        # Video Helper Suite's timestamp: a number, kept as restored.
        return [Widget(name, opts.get("default") if opts.get("default") is not None else 0,
                       kind="timestamp", spec=spec)]
    if kind == "INT":
        w = Widget(name, opts.get("default") if opts.get("default") is not None else 0,
                   kind="int", spec=spec)
        cag = opts.get("control_after_generate")
        if cag is None:
            cag = name in ("seed", "noise_seed")
        if cag:
            return [w] + _control(opts, cag if isinstance(cag, str) else "randomize", False)
        return [w]
    if kind == "FLOAT":
        w = Widget(name, opts.get("default") if opts.get("default") is not None else 0,
                   kind="float", spec=spec)
        if opts.get("control_after_generate"):
            return [w] + _control(opts, "fixed", False)
        return [w]
    if kind == "BOOLEAN":
        return [Widget(name, opts.get("default") if opts.get("default") is not None else False,
                       kind="bool", spec=spec)]
    if kind == "STRING":
        return [Widget(name, opts.get("default") if opts.get("default") is not None else "",
                       kind="string", spec=spec)]
    if kind == "COMBO":
        if opts.get("multi_select"):
            raise _Bad(f"input '{name}' is a multi-select combo, which this converter does "
                       f"not model")
        options = spec.get("options") or []
        if opts.get("default"):
            default = opts["default"]
        elif options:
            default = options[0]
        elif opts.get("remote"):
            default = "Loading..."
        else:
            default = _UNSET
        formats = opts.get("formats")
        if isinstance(formats, dict) and formats \
                and all(isinstance(v, list) for v in formats.values()):
            # Video Helper Suite: choosing a format adds its widgets after it.
            w = Widget(name, default, kind="formatcombo", spec=spec)
            return [w] + _format_children(w)
        w = Widget(name, default, kind="combo", spec=spec)
        cag = opts.get("control_after_generate")
        if cag:
            return [w] + _control(opts, cag if isinstance(cag, str) else "randomize", True)
        return [w]
    if kind == "IMAGEUPLOAD":
        return [Widget(name, "image", sent=False, kind="button")]
    if kind == "AUDIOUPLOAD":
        return [Widget(name, "", sent=False, kind="button")]
    if kind in ("AUDIO_UI", "RESOLUTION_PREVIEW"):
        return []   # a player or a preview: neither saved nor sent
    if kind == "IMAGECOMPARE":
        # Not saved, but sent: its value as built.
        return [Widget(name, ["", ""], saved=False, kind="imagecompare")]
    if kind == "COMFY_DYNAMICCOMBO_V3":
        choices = {}
        for option in opts.get("options") or []:
            if not isinstance(option, dict) or "key" not in option:
                raise _Bad(f"input '{name}' has a dynamic combo option the editor would reject")
            choices[option["key"]] = option.get("inputs") or {}
        w = Widget(name, next(iter(choices), _UNSET), kind="dyncombo",
                   spec={**spec, "choices": choices})
        return [w] + _dyn_children(w)
    if kind == "COMFY_AUTOGROW_V3":
        template = (opts.get("template") or {}).get("input") or {}
        for section in ("required", "optional"):
            for sub, raw in (template.get(section) or {}).items():
                sub_type = _spec(sub, raw, False)["type"]
                if _is_widget_type(sub_type):
                    raise _Bad(f"input '{name}' grows {sub_type} widgets as it is connected, "
                               f"which this converter does not model")
        return []
    return []


def _dyn_children(combo: Widget) -> List[Widget]:
    """What choosing the combo's current option adds right after it."""
    chosen = combo.spec["choices"].get(combo.value) if isinstance(combo.value, str) else None
    out: List[Widget] = []
    if not chosen:
        return out
    for section, optional in (("required", False), ("optional", True)):
        for key, raw in (chosen.get(section) or {}).items():
            sub = _spec(f"{combo.name}.{key}", raw, optional)
            for w in make_widgets(sub):
                w.group = w.group or combo.name
                out.append(w)
    return out


def _format_children(combo: Widget) -> List[Widget]:
    """The widgets Video Helper Suite adds after its `format` combo for the
    format chosen: each built as the editor builds a widget of that type."""
    chosen = combo.spec["opts"]["formats"].get(combo.value) \
        if isinstance(combo.value, str) else None
    out: List[Widget] = []
    for wdef in chosen or []:
        if not isinstance(wdef, list) or len(wdef) < 2 or not isinstance(wdef[0], str):
            raise _Bad(f"input '{combo.name}' has a format widget this converter cannot read")
        made = make_widgets(_spec(wdef[0], wdef[1:], False))
        if len(made) != 1:
            # Its script keeps the last widget the type made, which a widget
            # with a control after it would not be.
            raise _Bad(f"input '{combo.name}': format widget '{wdef[0]}' is not one plain "
                       f"widget, which this converter does not model")
        made[0].group = combo.name
        out.append(made[0])
    return out


def _in_group(widget: Widget, combo: str) -> bool:
    return widget.name.startswith(combo + ".")


def assign_values(widgets: List[Widget], values: Any, flat_specs: List[dict]) -> Tuple[int, int]:
    """Put saved values into the widgets as the editor does on load: by
    position over the widgets it saves, a dynamic combo rebuilding the
    widgets after it as it is set. Returns (values given, places there were)."""
    if isinstance(values, dict):
        # Saved by a node's own script as {name: value}; restored by name.
        i = 0
        while i < len(widgets):
            w = widgets[i]
            if w.name in values:
                _set(widgets, i, values[w.name])
            i += 1
        return len(values), len(values)
    values = list(values) if isinstance(values, list) else []
    values = _migrate(widgets, values, flat_specs)
    pos = 0
    i = 0
    while i < len(widgets):
        w = widgets[i]
        if w.saved:
            if pos < len(values):
                _set(widgets, i, values[pos])
            pos += 1
        i += 1
    return len(values), pos


def _set(widgets: List[Widget], i: int, value: Any) -> None:
    w = widgets[i]
    w.value = value
    if w.kind == "dyncombo":
        # The editor removes the option's widgets by name; the control widgets
        # its seeds brought are named otherwise, and stay where they were, as
        # files it saved show.
        rest = [x for x in widgets[i + 1:] if not _in_group(x, w.name)]
        widgets[i + 1:] = _dyn_children(w) + rest
    elif w.kind == "formatcombo":
        rest = [x for x in widgets[i + 1:] if x.group != w.name]
        widgets[i + 1:] = _format_children(w) + rest


def _migrate(widgets: List[Widget], values: list, flat_specs: List[dict]) -> list:
    """The editor's fix for graphs saved before forceInput inputs stopped
    having widgets: drop their placeholder values, when the count says so."""
    names = {w.name for w in widgets}
    flags: List[bool] = []
    for spec in flat_specs:
        force = bool(spec["opts"].get("forceInput"))
        if spec["name"] in names or force:
            flags.append(force)
            if spec["opts"].get("control_after_generate"):
                flags.append(False)
    if len(flags) != len(values) or not any(flags):
        return values
    return [v for v, drop in zip(values, flags) if not drop]


# ---- the graph -------------------------------------------------------------------


@dataclass
class Link:
    id: Any
    origin_id: Any
    origin_slot: int
    target_id: Any
    target_slot: int
    type: Any = None


@dataclass
class Slot:
    name: str
    type: Any
    link: Any = None
    widget: Optional[str] = None


class Node:
    """One node as the editor would hold it after loading."""

    def __init__(self, raw: dict, graph: "Graph") -> None:
        self.raw = raw
        self.graph = graph
        self.id = raw.get("id")
        self.type = raw.get("type")
        self.mode = raw.get("mode", ALWAYS) or ALWAYS
        self.title = raw.get("title")
        self.widgets: List[Widget] = []
        self.inputs: List[Slot] = []
        self.outputs: List[Any] = []
        self.virtual: Optional[str] = None
        self.subgraph: Optional["Graph"] = None
        self.definition: Optional[dict] = None
        self.properties = raw.get("properties") if isinstance(raw.get("properties"), dict) else {}

    def refuse(self, reason: str, exec_id: Any = None) -> Refused:
        return Refused(self.id if exec_id is None else exec_id, self.title or self.type,
                       self.type, reason)

    def widget(self, name: Optional[str]) -> Optional[Widget]:
        return next((w for w in self.widgets if w.name == name), None)


class Graph:
    def __init__(self, nodes: list, links: Iterable, subgraph: Optional[dict] = None) -> None:
        self.raw_nodes = nodes
        self.links: Dict[Any, Link] = {}
        for raw in links or []:
            link = _link(raw)
            if link is not None:
                self.links[link.id] = link
        self.sub = subgraph
        self.nodes: Dict[Any, Node] = {}
        self.order: List[Node] = []


def _link(raw: Any) -> Optional[Link]:
    if isinstance(raw, list) and len(raw) >= 5:
        return Link(raw[0], raw[1], raw[2], raw[3], raw[4], raw[5] if len(raw) > 5 else None)
    if isinstance(raw, dict) and "id" in raw:
        return Link(raw["id"], raw.get("origin_id"), raw.get("origin_slot"),
                    raw.get("target_id"), raw.get("target_slot"), raw.get("type"))
    return None


def _key(node_id: Any) -> str:
    return str(node_id)


def _numeric_id(node_id: Any) -> Optional[int]:
    """A node id as the integer the editor reads it as, or None."""
    if isinstance(node_id, bool):
        return None
    if isinstance(node_id, int):
        return node_id
    if isinstance(node_id, float) and node_id.is_integer():
        return int(node_id)
    if isinstance(node_id, str) and re.fullmatch(r"-?(0|[1-9][0-9]*)", node_id):
        return int(node_id)
    return None


def dedupe_subgraph_ids(wf: dict, subs: List[dict],
                        root_nodes: list) -> Tuple[List[dict], list]:
    """Renumber inner nodes whose ids are already taken, as the editor does
    when it loads a graph: an inner id that a root node or an earlier
    subgraph's node already has is given the next free id after the graph's
    last node id, and the subgraph's links, promoted widgets and every
    `proxyWidgets` naming it follow. Inputs are not changed; copies are
    returned."""
    import copy

    subs = copy.deepcopy(subs)
    root_nodes = copy.deepcopy(root_nodes)
    last = 0
    state = wf.get("state")
    if wf.get("version") != 0.4 and isinstance(state, dict) \
            and isinstance(state.get("lastNodeId"), (int, float)):
        last = max(last, int(state["lastNodeId"]))
    if "last_node_id" in wf:
        # Copied onto the graph as a field after the state, so it wins.
        value = wf["last_node_id"]
        last = int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) \
            else 0
    used_ids = {n["id"] for n in root_nodes
                if isinstance(n, dict) and isinstance(n.get("id"), int)
                and not isinstance(n.get("id"), bool)}
    used_keys = {_key(i) for i in used_ids}
    remaps: Dict[str, Dict[str, Any]] = {}
    for sub in subs:
        remap: Dict[str, Any] = {}
        for node in sub.get("nodes") or []:
            if not isinstance(node, dict) or "id" not in node:
                continue
            key = _key(node["id"])
            number = _numeric_id(node["id"])
            if number is not None and _key(number) != key:
                number = None
            if key in used_keys:
                while True:
                    last += 1
                    if last > 100_000_000:
                        raise Refused(None, None, None, "node id space exhausted")
                    if last not in used_ids:
                        break
                remap[key] = last
                node["id"] = last
                used_ids.add(last)
                used_keys.add(_key(last))
            else:
                used_keys.add(key)
                if number is not None:
                    used_ids.add(number)
                    last = max(last, number)
        if not remap:
            continue
        remaps[sub.get("id")] = remap
        for link in sub.get("links") or []:
            if isinstance(link, dict):
                for end in ("origin_id", "target_id"):
                    if _key(link.get(end)) in remap:
                        link[end] = remap[_key(link.get(end))]
            elif isinstance(link, list) and len(link) >= 5:
                for end in (1, 3):
                    if _key(link[end]) in remap:
                        link[end] = remap[_key(link[end])]
        for exposed in sub.get("widgets") or []:
            if isinstance(exposed, dict) and _key(exposed.get("id")) in remap:
                exposed["id"] = remap[_key(exposed["id"])]

    def patch_proxies(nodes: list) -> None:
        for node in nodes:
            if not isinstance(node, dict) or node.get("type") not in remaps:
                continue
            remap = remaps[node["type"]]
            props = node.get("properties")
            proxies = props.get("proxyWidgets") if isinstance(props, dict) else None
            if not isinstance(proxies, list):
                continue
            for entry in proxies:
                if isinstance(entry, list) and entry and _key(entry[0]) in remap:
                    entry[0] = _key(remap[_key(entry[0])])

    for sub in subs:
        patch_proxies(sub.get("nodes") or [])
    patch_proxies(root_nodes)
    return subs, root_nodes


def _refuse_group_nodes(groups: Any, root_nodes: list, subs: List[dict]) -> None:
    """A legacy group node is refused where it stands. The editor turns each
    one into a subgraph as it loads the graph, a muted or bypassed one too,
    and numbers the result itself; none of that is modelled here. A group the
    graph defines and never uses changes nothing the editor exports."""
    if not groups:
        return
    if not isinstance(groups, dict):
        raise Refused(None, None, None, "its extra.groupNodes is not a map of group definitions")
    for nodes, sub in [(root_nodes, None)] + [(s.get("nodes") or [], s) for s in subs]:
        for raw in nodes:
            kind = raw.get("type") if isinstance(raw, dict) else None
            if not isinstance(kind, str) or not kind.startswith(GROUP_PREFIXES) \
                    or kind[len(GROUP_PREFIXES[0]):] not in groups:
                continue
            where = f" (inside subgraph '{sub.get('name') or sub.get('id')}')" if sub else ""
            raise Refused(raw.get("id"), raw.get("title") or kind, kind,
                          f"it is a legacy group node{where}, which this converter does not "
                          f"expand; convert it to a subgraph and save again")


class Converter:
    def __init__(self, workflow: dict, object_info: dict,
                 now: Optional[datetime.datetime] = None) -> None:
        self.wf = workflow
        self.defs = object_info
        self.now = now
        self.subdefs: Dict[str, dict] = {}
        self.subgraphs: Dict[str, Graph] = {}
        # (instance object id, input name) -> the value its promoted widget holds.
        self.promoted: Dict[Tuple[int, str], Any] = {}

    # ---- loading -------------------------------------------------------------------

    def load(self) -> Graph:
        wf = self.wf
        if not is_saved_workflow(wf):
            raise Refused(None, None, None, "this is not a saved graph (no nodes and links)")
        extra = wf.get("extra") if isinstance(wf.get("extra"), dict) else {}
        definitions = wf.get("definitions") if isinstance(wf.get("definitions"), dict) else {}
        subs = [s for s in definitions.get("subgraphs") or [] if isinstance(s, dict)]
        root_nodes = wf.get("nodes") or []
        _refuse_group_nodes(extra.get("groupNodes"), root_nodes, subs)
        if subs:
            subs, root_nodes = dedupe_subgraph_ids(wf, subs, root_nodes)
        for sub in subs:
            if sub.get("id"):
                self.subdefs[sub["id"]] = sub
        for sub_id, sub in self.subdefs.items():
            self.subgraphs[sub_id] = Graph(sub.get("nodes") or [], sub.get("links") or [], sub)
        root = Graph(root_nodes, wf.get("links") or [])
        # Inner nodes are built before the graphs that hold them: a subgraph
        # node's promoted widgets start from its inner widgets' values.
        built: set = set()
        for sub_id in self._subgraph_order():
            self._build_graph(self.subgraphs[sub_id])
            built.add(sub_id)
        self._build_graph(root)
        return root

    def _subgraph_order(self) -> List[str]:
        order: List[str] = []
        state: Dict[str, int] = {}

        def visit(sub_id: str) -> None:
            if state.get(sub_id) == 2:
                return
            if state.get(sub_id) == 1:
                raise Refused(None, None, None, f"subgraph {sub_id} contains itself")
            state[sub_id] = 1
            for raw in self.subdefs[sub_id].get("nodes") or []:
                if isinstance(raw, dict) and raw.get("type") in self.subdefs:
                    visit(raw["type"])
            state[sub_id] = 2
            order.append(sub_id)

        for sub_id in self.subdefs:
            visit(sub_id)
        return order

    def _build_graph(self, graph: Graph) -> None:
        for raw in graph.raw_nodes:
            if not isinstance(raw, dict) or "id" not in raw:
                raise Refused(None, None, None, "a node has no id")
            node = Node(raw, graph)
            if _key(node.id) in graph.nodes:
                raise node.refuse("two nodes share this id")
            graph.nodes[_key(node.id)] = node
            graph.order.append(node)
        for node in graph.order:
            try:
                self._build_node(node)
            except _Bad as bad:
                raise node.refuse(str(bad)) from None

    def _saved_inputs(self, node: Node) -> List[dict]:
        out = []
        for raw in node.raw.get("inputs") or []:
            if isinstance(raw, dict) and isinstance(raw.get("name"), str):
                out.append(raw)
        return out

    def _build_node(self, node: Node) -> None:
        kind = node.type
        saved = self._saved_inputs(node)
        if kind in self.subdefs:
            self._build_instance(node, saved)
            return
        if kind in NOTES:
            node.virtual = "note"
            return
        if kind in (REROUTE, SET_NODE):
            node.virtual = "reroute"
            node.inputs = [Slot(s["name"], s.get("type"), s.get("link")) for s in saved[:1]]
            node.outputs = ["*"]
            return
        if kind == GET_NODE:
            node.virtual = "get"
            node.outputs = ["*"]
            return
        if kind == PRIMITIVE:
            node.virtual = "primitive"
            values = node.raw.get("widgets_values")
            if isinstance(values, list) and values:
                node.widgets = [Widget("value", values[0])]
            node.outputs = ["*"]
            return
        if not isinstance(kind, str) or kind not in self.defs:
            raise node.refuse("the server has no node of this type (a custom node missing?)")
        if kind in REWORKED:
            raise node.refuse("the editor's own scripts rework this node's widgets, which "
                              "this converter does not model")
        definition = self.defs[kind]
        if not isinstance(definition, dict):
            raise node.refuse("its definition in /object_info is not an object")
        node.definition = definition
        if node.title is None:
            node.title = definition.get("display_name") or kind
        specs, flat = ordered_specs(kind, definition)
        widgets: List[Widget] = []
        for spec in specs:
            widgets += make_widgets(spec)
        values = node.raw.get("widgets_values")
        if kind.startswith(VHS_PREFIX):
            values = self._vhs_values(node, values)
        elif any(w.kind == "formatcombo" for w in widgets):
            raise node.refuse("its format widgets are added by a script this converter "
                              "does not know")
        given, places = assign_values(widgets, values, flat)
        custom = str(definition.get("python_module") or "").startswith("custom_nodes")
        if custom and given > places and not isinstance(values, dict):
            # More values than the definition has places for: its own scripts
            # add widgets. Fewer is a definition that grew since the save,
            # which the editor fills with defaults, as is done here.
            raise node.refuse(
                f"it was saved with {given} widget value(s) where its definition has {places}; "
                f"its own scripts may add widgets this converter cannot see")
        node.widgets = widgets
        widget_names = {w.name for w in widgets}
        # Inputs a multi-input autogrow group adds carry a placeholder widget
        # that is neither saved nor sent.
        shims = tuple(spec["name"] + "." for spec in specs if spec["type"] == "COMFY_AUTOGROW_V3")
        # Inputs as the editor holds them: the saved ones (links by name), and
        # the widget inputs it left out of the file, after the last widget input.
        defined = {}
        for spec in specs:
            defined[spec["name"]] = spec
        inputs: List[Slot] = []
        for s in saved:
            spec = defined.get(s["name"])
            typ = s.get("type")
            if spec is not None and spec["type"] not in ("COMFY_MATCHTYPE_V3",):
                typ = spec["type"] if spec["type"] != "COMBO" else "COMBO"
            is_widget = s["name"] in widget_names
            if s.get("widget") and not is_widget and spec is not None \
                    and spec["type"] in _DISPLAY_ONLY:
                # A player or preview an older editor kept as a slot.
                continue
            if s.get("widget") and not is_widget and not (shims and s["name"].startswith(shims)):
                raise node.refuse(f"input '{s['name']}' is saved as a widget this converter "
                                  f"does not know")
            inputs.append(Slot(s["name"], typ, s.get("link"), s["name"] if is_widget else None))
        have = {s.name for s in inputs}
        for w in widgets:
            if w.kind in ("control", "button") or w.name in have or not w.sent:
                continue
            spec = w.spec
            if spec.get("opts", {}).get("socketless"):
                continue
            after = max((i for i, s in enumerate(inputs) if s.widget), default=None)
            if after is None:
                after = max((i for i, s in enumerate(inputs) if s.name in defined), default=-1)
            inputs.insert(after + 1, Slot(w.name, spec.get("type"), None, w.name))
            have.add(w.name)
        node.inputs = inputs
        outputs = definition.get("output") or []
        saved_out = [o for o in node.raw.get("outputs") or [] if isinstance(o, dict)]
        node.outputs = []
        for i, out in enumerate(outputs):
            typ = "COMBO" if isinstance(out, list) else out
            if typ == "COMFY_MATCHTYPE_V3":
                typ = saved_out[i].get("type", "*") if i < len(saved_out) else "*"
            node.outputs.append(typ)
        node.outputs += [o.get("type") for o in saved_out[len(outputs):]]

    @staticmethod
    def _vhs_values(node: Node, values: Any) -> Any:
        """Video Helper Suite's own restore: values by name, an old name read
        for a renamed widget. Its older saves (values by position, the
        retired force_size) go through migrations not modelled here."""
        if values is None or values == []:
            return values
        if not isinstance(values, dict):
            raise node.refuse("its values were saved by position, by an older version of its "
                              "scripts; open it in a current editor and save it again")
        if "force_size" in values:
            raise node.refuse("it carries the retired force_size value, which its scripts "
                              "migrate; open it in a current editor and save it again")
        values = dict(values)
        for name, old in VHS_RENAMED.get(node.type, {}).items():
            if name not in values and old in values:
                values[name] = values[old]
        return values

    def _build_instance(self, node: Node, saved: List[dict]) -> None:
        sub = self.subdefs[node.type]
        graph = self.subgraphs[node.type]
        node.virtual = "subgraph"
        node.subgraph = graph
        if node.title is None:
            node.title = sub.get("name") or node.type
        by_name = {s["name"]: s for s in saved}
        for raw in sub.get("inputs") or []:
            name = raw.get("name")
            slot = Slot(name, raw.get("type"), (by_name.get(name) or {}).get("link"))
            node.inputs.append(slot)
        node.outputs = [raw.get("type") for raw in sub.get("outputs") or []]
        props = node.properties
        proxies = [p for p in props.get("proxyWidgets") or []
                   if isinstance(p, list) and len(p) >= 2 and not str(p[1]).startswith("$$")]
        values = node.raw.get("widgets_values")
        if proxies and values:
            raise node.refuse("it keeps values on legacy promoted widgets (proxyWidgets); "
                              "open it in a current editor and save it again")
        # Each input that reaches a widget inside stands for that widget.
        for index, slot in enumerate(node.inputs):
            found = self._promoted_source(graph, sub, index)
            if found is not _UNSET:
                slot.widget = slot.name
                self.promoted[(id(node), slot.name)] = found
        quarantine = {}
        for entry in reversed(props.get("proxyWidgetErrorQuarantine") or []):
            if not isinstance(entry, dict):
                continue
            original = entry.get("originalEntry")
            if (isinstance(original, list) and len(original) >= 2 and str(original[0]) == "-1"
                    and "hostValue" in entry and entry["hostValue"] is not None):
                quarantine.setdefault(original[1], entry["hostValue"])
        if isinstance(values, dict):
            raise node.refuse("a subgraph node's values are saved by name, which the editor "
                              "does not read")
        values = values if isinstance(values, list) else []
        n = 0
        for slot in node.inputs:
            if not slot.widget:
                continue
            if slot.name in quarantine:
                value = quarantine[slot.name]
            else:
                value = values[n] if n < len(values) else _UNSET
            if value is not _UNSET:
                self.promoted[(id(node), slot.name)] = value
            n += 1

    def _promoted_source(self, graph: Graph, sub: dict, index: int) -> Any:
        """The value of the inner widget a subgraph input stands for, or _UNSET."""
        raw = (sub.get("inputs") or [])[index]
        for link_id in raw.get("linkIds") or []:
            link = graph.links.get(link_id)
            if link is None:
                continue
            target = graph.nodes.get(_key(link.target_id))
            if target is None:
                continue
            slot = next((s for s in target.inputs if s.link == link_id), None)
            if slot is None or not slot.widget:
                continue
            if target.virtual == "subgraph":
                value = self.promoted.get((id(target), slot.name), _UNSET)
                if value is not _UNSET:
                    return value
                continue
            widget = target.widget(slot.widget)
            if widget is not None:
                return widget.value
        return _UNSET

    # ---- the editor's run before export ---------------------------------------------

    def apply_primitives(self, graphs: Iterable[Graph]) -> None:
        for graph in graphs:
            for node in graph.order:
                if node.virtual != "primitive" or not node.widgets:
                    continue
                value = node.widgets[0].value
                if value and node.properties.get("Run widget replace on values"):
                    raise node.refuse("it runs the %...% replacement on its value, which this "
                                      "converter does not")
                for link in graph.links.values():
                    if _key(link.origin_id) != _key(node.id) or link.origin_slot != 0:
                        continue
                    target = graph.nodes.get(_key(link.target_id))
                    if target is None:
                        continue
                    slot = next((s for s in target.inputs if s.link == link.id), None)
                    if slot is None or not slot.widget:
                        continue
                    if target.virtual == "subgraph":
                        raise node.refuse("it feeds a subgraph node's input, which the editor "
                                          "resolves inconsistently; feed the inner node instead")
                    widget = target.widget(slot.widget)
                    if widget is None:
                        continue
                    owner = target.widget(widget.group) if widget.group else None
                    if owner is not None and owner.kind == "formatcombo":
                        raise node.refuse(f"it feeds '{widget.name}', a widget the node's own "
                                          f"script adds after it loads, which the editor does "
                                          f"not bind a primitive to reliably")
                    widget.value = _after_set(target, widget, value)

    # ---- export ---------------------------------------------------------------------

    def export(self) -> Dict[str, dict]:
        root = self.load()
        self.apply_primitives([root, *self.subgraphs.values()])
        # (exec id, node, chain of instances) for everything that runs.
        self.found: List[Tuple[str, Node, Tuple[Node, ...]]] = []
        for node in root.order:
            if node.virtual == "subgraph":
                if node.mode in (NEVER, BYPASS):
                    continue
                self._inner(node, (node,), set())
            else:
                self.found.append((_key(node.id), node, ()))
        output: Dict[str, dict] = {}
        for exec_id, node, chain in self.found:
            if node.virtual or node.mode in (NEVER, BYPASS):
                continue
            output[exec_id] = self._serialise(exec_id, node, chain)
        for entry in output.values():
            for name, value in list(entry["inputs"].items()):
                if (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
                        and value[0] not in output):
                    del entry["inputs"][name]
        return output

    def _inner(self, instance: Node, chain: Tuple[Node, ...], seen: set) -> None:
        if id(instance.subgraph) in seen:
            raise instance.refuse("its subgraph contains itself")
        seen = seen | {id(instance.subgraph)}
        path = ":".join(_key(n.id) for n in chain)
        for node in instance.subgraph.order:
            if node.virtual == "subgraph":
                # The editor walks into a nested subgraph whatever its mode.
                self._inner(node, chain + (node,), seen)
            else:
                self.found.append((f"{path}:{_key(node.id)}", node, chain))

    def _serialise(self, exec_id: str, node: Node, chain: Tuple[Node, ...]) -> dict:
        inputs: Dict[str, Any] = {}
        for i, w in enumerate(node.widgets):
            if not w.name or not w.sent:
                continue
            value = self._send_value(exec_id, node, w)
            if value is _UNSET:
                continue
            inputs[w.name] = {"__value__": value} if isinstance(value, list) else value
        for index, slot in enumerate(node.inputs):
            resolved = self.resolve_input(chain, node, index, set())
            if resolved is None:
                continue
            if resolved[0] == "value":
                value = resolved[1]
                if value is _UNSET:
                    inputs.pop(slot.name, None)
                    continue
                inputs[slot.name] = {"__value__": value} if isinstance(value, list) else value
                continue
            inputs[slot.name] = [resolved[1], int(resolved[2])]
        return {"inputs": inputs, "class_type": node.type, "_meta": {"title": node.title}}

    def _send_value(self, exec_id: str, node: Node, w: Widget) -> Any:
        value = w.value
        if w.kind == "string" and w.spec.get("opts", {}).get("dynamicPrompts") is True \
                and isinstance(value, str):
            try:
                value = dynamic_prompt(value)
            except _Bad as bad:
                raise node.refuse(f"widget '{w.name}': {bad}", exec_id) from None
        if node.type in SAVE_NODES and w.name == "filename_prefix" and isinstance(value, str):
            try:
                value = text_replacements(value, self.now)
            except _Bad as bad:
                raise node.refuse(f"widget '{w.name}': {bad}", exec_id) from None
        return value

    # ---- following links, as the editor's ExecutableNodeDTO does ---------------------

    def _exec_id(self, chain: Tuple[Node, ...], node: Node) -> str:
        return ":".join([_key(n.id) for n in chain] + [_key(node.id)])

    def _visit(self, visited: set, chain: Tuple[Node, ...], node: Node, tag: str) -> None:
        key = (id(chain[-1].subgraph) if chain else None, _key(node.id), tag)
        if key in visited:
            raise node.refuse("its links go round in a circle", self._exec_id(chain, node))
        visited.add(key)

    def resolve_input(self, chain: Tuple[Node, ...], node: Node, index: int, visited: set,
                      want: Any = None):
        """What feeds input `index`: ("link", origin_id, slot), ("value", v), or None."""
        self._visit(visited, chain, node, f"I{index}")
        if index >= len(node.inputs):
            raise node.refuse(f"it has no input {index} to follow", self._exec_id(chain, node))
        slot = node.inputs[index]
        if slot.link is None:
            return None
        link = node.graph.links.get(slot.link)
        if link is None:
            raise node.refuse(f"input '{slot.name}' names link {slot.link}, which the graph "
                              f"does not have", self._exec_id(chain, node))
        if chain and _key(link.origin_id) == _key(SUBGRAPH_INPUT_ID):
            instance = chain[-1]
            outer_chain = chain[:-1]
            if not isinstance(link.origin_slot, int) or not 0 <= link.origin_slot < len(instance.inputs):
                raise instance.refuse(f"a link inside it starts at subgraph input "
                                      f"{link.origin_slot}, which it does not have",
                                      self._exec_id(outer_chain, instance))
            outer = instance.inputs[link.origin_slot]
            if outer.link is None:
                if not outer.widget:
                    return None
                return ("value", self.promoted.get((id(instance), outer.name), _UNSET))
            return self.resolve_input(outer_chain, instance, link.origin_slot, visited)
        origin = node.graph.nodes.get(_key(link.origin_id))
        if origin is None:
            raise node.refuse(f"input '{slot.name}' is linked from node {link.origin_id}, which "
                              f"the graph does not have", self._exec_id(chain, node))
        return self.resolve_output(chain, origin, link.origin_slot,
                                   want if want is not None else slot.type, visited)

    def resolve_output(self, chain: Tuple[Node, ...], node: Node, slot: int, want: Any,
                       visited: set):
        self._visit(visited, chain, node, f"O{slot}")
        if node.mode == NEVER:
            return None
        if node.mode == BYPASS:
            index = self._bypass_index(chain, node, slot, want)
            if index == -1:
                return None
            return self.resolve_input(chain, node, index, visited)
        if node.virtual == "subgraph":
            sub = node.subgraph.sub or {}
            outs = sub.get("outputs") or []
            if not isinstance(slot, int) or not 0 <= slot < len(outs):
                raise node.refuse(f"it has no output {slot}", self._exec_id(chain, node))
            link_ids = outs[slot].get("linkIds") or []
            link = node.subgraph.links.get(link_ids[0]) if link_ids else None
            if link is None:
                return None
            if _key(link.origin_id) == _key(SUBGRAPH_INPUT_ID):
                raise node.refuse(f"output '{outs[slot].get('name')}' is wired straight to one "
                                  f"of its inputs, which the editor cannot export",
                                  self._exec_id(chain, node))
            inner = node.subgraph.nodes.get(_key(link.origin_id))
            if inner is None:
                raise node.refuse(f"output '{outs[slot].get('name')}' comes from a node the "
                                  f"subgraph does not have", self._exec_id(chain, node))
            return self.resolve_output(chain + (node,), inner, link.origin_slot, want, visited)
        if node.virtual == "get":
            setter = self._setter(chain, node)
            return self.resolve_input(chain, setter, 0, visited, want)
        if node.virtual:
            if isinstance(slot, int) and 0 <= slot < len(node.inputs) and node.inputs[slot].link is not None:
                return self.resolve_input(chain, node, slot, visited, want)
            return None
        return ("link", self._exec_id(chain, node), slot)

    def _setter(self, chain: Tuple[Node, ...], node: Node) -> Node:
        values = node.raw.get("widgets_values")
        name = values[0] if isinstance(values, list) and values else None
        setters = [n for n in node.graph.order if n.type == SET_NODE
                   and isinstance(n.raw.get("widgets_values"), list)
                   and n.raw["widgets_values"][:1] == [name]]
        if len(setters) != 1:
            raise node.refuse(f"it gets '{name}', which {len(setters)} Set nodes in its graph "
                              f"set; exactly one must", self._exec_id(chain, node))
        return setters[0]

    def _bypass_index(self, chain: Tuple[Node, ...], node: Node, slot: int, want: Any) -> int:
        inputs = node.inputs
        if not isinstance(slot, int) or not 0 <= slot < len(node.outputs):
            raise node.refuse(f"it has no output {slot} to bypass", self._exec_id(chain, node))
        out_type = node.outputs[slot]
        if want in ("*", ""):
            if not inputs:
                raise node.refuse("it is bypassed but has no input to pass on",
                                  self._exec_id(chain, node))
            return slot if len(inputs) > slot else 0
        if slot < len(inputs):
            opposite = inputs[slot]
            if valid_connection(opposite.type, out_type) and valid_connection(opposite.type, want):
                return slot
        for i, s in enumerate(inputs):
            if s.type == want:
                return i
        for i, s in enumerate(inputs):
            if valid_connection(s.type, out_type) and valid_connection(s.type, want):
                return i
        return -1


def _after_set(target: Node, widget: Widget, value: Any) -> Any:
    """A value written into a widget by a primitive node, after the widget's
    own callback has had it: numbers are rounded the way the widget rounds."""
    spec = widget.spec.get("opts", {}) if widget.spec else {}
    props = target.properties
    if widget.kind == "int" and isinstance(value, (int, float)) and not isinstance(value, bool):
        if target.type == "PrimitiveInt":
            step = props.get("step") or 1
            low = props.get("min") if props.get("min") is not None else -(2 ** 63)
        else:
            step = spec.get("step") or 1
            low = spec.get("min") if spec.get("min") is not None else 0
        if step == 1:
            return _js_round(value)
        offset = math.fmod(low, step)
        return _js_round((value - offset) / step) * step + offset
    if widget.kind == "float" and isinstance(value, (int, float)) and not isinstance(value, bool):
        if target.type == "PrimitiveFloat":
            precision = props.get("precision") if props.get("precision") is not None else 1
            rnd = props.get("round") or (10 ** -precision if isinstance(precision, (int, float))
                                         else 0.1)
            low = props.get("min") if props.get("min") is not None else -math.inf
            high = props.get("max") if props.get("max") is not None else math.inf
        else:
            step = spec.get("step") if spec.get("step") is not None else 0.5
            precision = max(0, -math.floor(math.log10(step))) if step > 0 else 0
            rnd = 10 ** -precision if precision and not spec.get("round") else spec.get("round")
            low = spec.get("min") if spec.get("min") is not None else 0
            high = spec.get("max") if spec.get("max") is not None else 2048
        if not rnd:
            return value
        rounded = _js_round(value / rnd) * rnd
        # JS toFixed: the exact binary value, halves away from zero.
        fixed = float(Decimal(rounded).quantize(Decimal(1).scaleb(-int(precision)),
                                                rounding=ROUND_HALF_UP))
        return min(max(fixed, low), high)
    return value


def _js_round(x: float) -> int:
    return int(math.floor(x + 0.5))


def valid_connection(a: Any, b: Any) -> bool:
    """The editor's LiteGraph.isValidConnection."""
    if a in ("", "*", None, 0):
        return True
    if b in ("", "*", None, 0):
        return True
    if a == b:
        return True
    a, b = str(a).lower(), str(b).lower()
    if "," not in a and "," not in b:
        return a == b
    return any(valid_connection(x, y) for x in a.split(",") for y in b.split(","))


# ---- text the editor rewrites as it queues --------------------------------------------


_COMMENTS = re.compile(r"/\*[\s\S]*?\*/|//.*")


def dynamic_prompt(text: str) -> str:
    """The editor's processDynamicPrompt: comments stripped, escapes kept,
    `{a|b}` drawn at random — refused, since the draw cannot be reproduced."""
    src = _COMMENTS.sub("", text)
    i = 0

    def escape() -> str:
        nonlocal i
        nxt = src[i] if i < len(src) else "undefined"
        i += 1
        return "\\" + nxt

    def choice() -> str:
        nonlocal i
        options: List[str] = []
        current = ""
        depth = 0
        while i < len(src):
            ch = src[i]
            i += 1
            if ch == "\\":
                current += escape()
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                if not depth:
                    break
                depth -= 1
            elif ch == "|" and not depth:
                options.append(current)
                current = ""
                continue
            current += ch
        options.append(current)
        if len(options) > 1:
            raise _Bad("its text has {a|b} choices, which the editor draws at random each "
                       "time it queues; pick one")
        return _inner_dynamic(options[0])

    out = ""
    while i < len(src):
        ch = src[i]
        i += 1
        if ch == "\\":
            out += escape()
        elif ch == "{":
            out += choice()
        else:
            out += ch
    return re.sub(r"\\([{}|])", r"\1", out)


def _inner_dynamic(text: str) -> str:
    # The chosen option is processed again, comments, escapes and all.
    return dynamic_prompt(text)


_DATE = re.compile(r"dd?|MM?|hh?|mm?|ss?|yyy?y?")


def _format_date(fmt: str, when: datetime.datetime) -> str:
    parts = {"d": when.day, "M": when.month, "h": when.hour, "m": when.minute, "s": when.second}

    def one(m: re.Match) -> str:
        text = m.group(0)
        if text == "yy":
            return str(when.year)[2:]
        if text == "yyyy":
            return str(when.year)
        if text[0] in parts:
            return str(parts[text[0]]).rjust(len(text), "0")
        return text

    return _DATE.sub(one, fmt)


def text_replacements(value: str, now: Optional[datetime.datetime] = None) -> str:
    """The editor's %...% replacement on a save node's filename prefix. Dates
    are filled in; a %Node.widget% reference is refused."""

    def one(m: re.Match) -> str:
        text = m.group(1)
        split = text.split(".")
        if len(split) != 2:
            if split[0].startswith("date:"):
                return _format_date(split[0][5:], now or datetime.datetime.now())
            return m.group(0)
        raise _Bad(f"it refers to another node's widget ({m.group(0)}), which this converter "
                   f"does not look up")

    return re.sub(r"%([^%]+)%", one, value)


def convert(workflow: dict, object_info: dict,
            now: Optional[datetime.datetime] = None) -> Dict[str, dict]:
    """The API prompt the editor would queue for `workflow`, given the
    server's node definitions. Raises `Refused` naming the node it cannot
    convert exactly."""
    if not isinstance(object_info, dict) or not object_info:
        raise Refused(None, None, None, "no node definitions to convert with")
    return Converter(workflow, object_info, now).export()
