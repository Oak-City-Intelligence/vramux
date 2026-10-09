"""What the workflow server's own `/prompt` would certainly refuse, found
from the front's snapshot of its node definitions before the card moves.

The server walks back from every output node (`validate_prompt`,
`validate_inputs`) and refuses a prompt when no output survives. This walk
is the same, in the same shapes, but it reports only what no hook on the
server can overrule:

* a required input that is missing;
* a link that is not a pair, names a node that is not in the prompt, or an
  output slot the node does not have;
* a link whose output type cannot feed the input, by the server's own
  matching rules (`*`, comma-joined types, match types);
* a combo value missing from a list of files in the server's model folders
  (a list the snapshot holds folder by folder: other combos may be
  overruled by a node's own validation hook, which the definitions do not
  show, or filled by uploads the front holds);
* no output node at all.

A node with an input the server reshapes as it validates (a dynamic input),
or one the snapshot does not spell out, is not judged itself, but the
server still walks every link under a name the node declares, whatever its
type: those links are followed through it, held to the checks the server
makes of any link (the node is in the prompt, the slot exists), and what
fails behind it fails it. A prompt with a class the server might swap for
another, or whose definition the snapshot lacks, is not judged at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

MATCH_TYPE = "COMFY_MATCHTYPE_V3"
# Types that stand for any other: the server's own `*`, and the names custom
# packs give the str subclass that compares equal to everything.
_ANY = frozenset({"*", "any", "anytype", "any_type"})
# Placeholder entries some loaders put among the files in their list.
_NOT_FILES = frozenset({"", "None", "none"})


@dataclass
class Verdict:
    ok: bool
    error: Optional[dict] = None
    node_errors: Dict[str, dict] = field(default_factory=dict)

    def body(self) -> dict:
        return {"error": self.error, "node_errors": self.node_errors}


class _Raised(Exception):
    """What would raise inside the server's validation, and how it says it."""

    def __init__(self, exc: BaseException) -> None:
        super().__init__(str(exc))
        self.kind = type(exc).__qualname__


def _dynamic(kind: Any) -> bool:
    return (isinstance(kind, str) and kind.startswith("COMFY_") and kind.endswith("_V3")
            and kind != MATCH_TYPE)


def _any(kind: str) -> bool:
    return kind.strip().lower() in _ANY


def type_fits(received: Any, wanted: Any) -> bool:
    """The server's `validate_node_input`, non-strict."""
    if received == wanted:
        return True
    if isinstance(received, str) and _any(received) or isinstance(wanted, str) and _any(wanted):
        return True
    if MATCH_TYPE in (received, wanted):
        return True
    if isinstance(received, list) and wanted == "COMBO":
        return True
    if not isinstance(received, str) or not isinstance(wanted, str):
        return False
    got = {t.strip() for t in received.split(",")}
    want = {t.strip() for t in wanted.split(",")}
    if any(_any(t) for t in got | want):
        return True
    return bool(got & want)


def model_files(routes: Dict[str, Any]) -> frozenset:
    files = set()
    for route, body in routes.items():
        if route.startswith("/models/") and isinstance(body, list):
            files.update(x for x in body if isinstance(x, str))
    return frozenset(files)


class _Walk:
    def __init__(self, prompt: dict, defs: dict, files: frozenset) -> None:
        self.prompt = prompt
        self.defs = defs
        self.files = files
        self.validated: Dict[str, Tuple[bool, list, str]] = {}

    def _judged(self, node_id: str) -> bool:
        """Whether this node is judged here at all."""
        node = self.prompt[node_id]
        d = self.defs.get(node.get("class_type"))
        if not isinstance(node.get("inputs"), dict) or not _complete(d):
            return False
        for section in ("required", "optional"):
            for raw in (d["input"].get(section) or {}).values():
                if not isinstance(raw, list) or not raw or _dynamic(raw[0]):
                    return False
        return True

    def _file_combo(self, options: Any, extra: dict) -> bool:
        if not isinstance(options, list) or not self.files:
            return False
        if any("upload" in k or k in ("remote", "image_folder") for k in extra):
            return False
        names = [o for o in options if o not in _NOT_FILES]
        return bool(names) and all(isinstance(o, str) and o in self.files for o in names)

    def _link(self, node_id: str, name: str, val: list, kind: Any, info: list,
              visiting: List[str], typed: bool) -> Tuple[bool, Optional[dict]]:
        """Follow one linked input as the server does: whether the node stays
        valid, and the error the link puts on it, if any."""
        if len(val) != 2:
            return False, {
                "type": "bad_linked_input",
                "message": "Bad linked input, must be a length-2 list of "
                           "[node_id, slot_index]",
                "details": name,
                "extra_info": {"input_name": name, "input_config": info,
                               "received_value": val}}
        source_id = val[0]
        try:
            source = self.prompt[source_id]
            source_def = self.defs.get(source.get("class_type"))
            if not _complete(source_def):
                return True, None
            received = tuple(source_def["output"])[val[1]]
        except (KeyError, IndexError, TypeError) as exc:
            raise _Raised(exc)
        if typed and not type_fits(received, kind):
            return False, {
                "type": "return_type_mismatch",
                "message": "Return type mismatch between linked nodes",
                "details": f"{name}, received_type({received}) mismatch "
                           f"input_type({kind})",
                "extra_info": {"input_name": name, "input_config": info,
                               "received_type": received, "linked_node": val}}
        visiting.append(node_id)
        try:
            upstream = self.node(source_id, visiting)
        except _Raised as exc:
            self.validated[source_id] = (False, [{
                "type": "exception_during_inner_validation",
                "message": "Exception when validating inner node",
                "details": str(exc),
                "extra_info": {"input_name": name, "input_config": info,
                               "exception_message": str(exc),
                               "exception_type": exc.kind, "traceback": [],
                               "linked_node": val}}], source_id)
            return False, None
        finally:
            visiting.pop()
        return upstream[0] is not False, None

    def _links_only(self, node_id: str, visiting: List[str]) -> Tuple[bool, list, str]:
        """A node not judged here still has its links walked by the server,
        whatever their types: follow those under declared, non-dynamic
        names, and take the node as failed only when what is behind it fails
        or a link raises. Its own values and types are the server's."""
        node = self.prompt[node_id]
        inputs = node.get("inputs")
        d = self.defs.get(node.get("class_type"))
        if not isinstance(inputs, dict) or not isinstance(d, dict) \
                or not isinstance(d.get("input"), dict):
            return True, [], node_id
        valid = True
        errors: List[dict] = []
        for category in ("required", "optional"):
            section = d["input"].get(category)
            if not isinstance(section, dict):
                continue
            for name, raw in section.items():
                if not isinstance(raw, list) or not raw or _dynamic(raw[0]):
                    continue
                val = inputs.get(name)
                if not isinstance(val, list):
                    continue
                extra = raw[1] if len(raw) > 1 and isinstance(raw[1], dict) else {}
                fine, error = self._link(node_id, name, val, raw[0], [raw[0], extra],
                                         visiting, typed=False)
                if error is not None:
                    errors.append(error)
                valid = valid and fine
        ret = self.validated.get(node_id, (True, [], node_id))
        ret = (ret[0] and valid and not errors,
               ret[1] + [e for e in errors if e not in ret[1]], node_id)
        self.validated[node_id] = ret
        return ret

    def node(self, node_id: str, visiting: List[str]) -> Tuple[bool, list, str]:
        if node_id in self.validated:
            return self.validated[node_id]
        if node_id in visiting:
            # A cycle: nothing certain here.
            return True, [], node_id
        if not self._judged(node_id):
            return self._links_only(node_id, visiting)
        node = self.prompt[node_id]
        inputs = node["inputs"]
        d = self.defs[node["class_type"]]
        errors: List[dict] = []
        valid = True
        for category in ("required", "optional"):
            for name, raw in (d["input"].get(category) or {}).items():
                kind = raw[0]
                extra = raw[1] if len(raw) > 1 and isinstance(raw[1], dict) else {}
                info = [kind, extra]
                if name not in inputs:
                    if category == "required":
                        errors.append({"type": "required_input_missing",
                                       "message": "Required input is missing",
                                       "details": name, "extra_info": {"input_name": name}})
                    continue
                val = inputs[name]
                if isinstance(val, list):
                    fine, error = self._link(node_id, name, val, kind, info, visiting,
                                             typed=True)
                    if error is not None:
                        errors.append(error)
                    elif not fine:
                        valid = False
                    continue
                if isinstance(val, dict) and "__value__" in val:
                    val = val["__value__"]
                options = kind if isinstance(kind, list) else (
                    extra.get("options") if kind == "COMBO" else None)
                if options is None or not self._file_combo(options, extra):
                    continue
                if extra.get("multiselect", False) and isinstance(val, list):
                    bad = [v for v in val if v not in options]
                else:
                    bad = [val] if val not in options else []
                if bad:
                    config, listed = info, str(options)
                    if len(options) > 20:
                        config, listed = None, f"(list of length {len(options)})"
                    errors.append({
                        "type": "value_not_in_list", "message": "Value not in list",
                        "details": f"{name}: {', '.join(repr(v) for v in bad)} not in {listed}",
                        "extra_info": {"input_name": name, "input_config": config,
                                       "received_value": val}})
        ret = self.validated.get(node_id, (True, [], node_id))
        ret = (ret[0] and valid and not errors,
               ret[1] + [e for e in errors if e not in ret[1]], node_id)
        self.validated[node_id] = ret
        return ret


def _complete(d: Any) -> bool:
    return (isinstance(d, dict) and isinstance(d.get("input"), dict)
            and isinstance(d.get("output"), list))


def validate(prompt: dict, routes: Dict[str, Any], targets: Any = None) -> Optional[Verdict]:
    """The server's verdict on an API prompt, where it is certain, else None.

    `targets` is the body's `partial_execution_targets`, if it has one."""
    defs = routes.get("/object_info")
    if not isinstance(defs, dict) or not defs:
        return None
    if targets is not None and not isinstance(targets, list):
        return None
    for node in prompt.values():
        if not isinstance(node, dict) or node.get("class_type") not in defs:
            return None
    if not all(_complete(defs[n["class_type"]]) for n in prompt.values()):
        return None
    outputs = [x for x, n in prompt.items()
               if defs[n["class_type"]].get("output_node") is True
               and (targets is None or x in targets)]
    if not outputs:
        return Verdict(False, {"type": "prompt_no_outputs", "message": "Prompt has no outputs",
                               "details": "", "extra_info": {}})
    walk = _Walk(prompt, defs, model_files(routes))
    good, failed, node_errors = [], [], {}
    for o in outputs:
        try:
            valid, reasons, _ = walk.node(o, [])
        except _Raised as exc:
            valid = False
            reasons = [{"type": "exception_during_validation",
                        "message": "Exception when validating node", "details": str(exc),
                        "extra_info": {"exception_type": exc.kind, "traceback": []}}]
            walk.validated[o] = (False, reasons, o)
        if valid is True:
            good.append(o)
            continue
        failed.append((o, reasons))
        for node_id, (ok, why, _) in walk.validated.items():
            if ok is not True and why:
                if node_id not in node_errors:
                    node_errors[node_id] = {"errors": why, "dependent_outputs": [],
                                            "class_type": prompt[node_id]["class_type"]}
                node_errors[node_id]["dependent_outputs"].append(o)
    if good:
        return Verdict(True, None, node_errors)
    details = "\n".join(f"{e['message']}: {e['details']}" for _, why in failed for e in why)
    return Verdict(False, {"type": "prompt_outputs_failed_validation",
                           "message": "Prompt outputs failed validation",
                           "details": details, "extra_info": {}}, node_errors)
