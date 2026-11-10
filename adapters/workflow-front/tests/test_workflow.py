"""A saved graph converted to the API prompt the editor would queue for it.

The node definitions and graphs here are small and made up; they carry the
shapes the editor saves (widget values by position, links as arrays at the
top and as objects inside subgraphs, hidden control values after seeds).
"""

from __future__ import annotations

import datetime

import pytest

from workflow_front.workflow import Refused, convert, is_saved_workflow

DEFS = {
    "CheckpointLoader": {
        "input": {"required": {"ckpt_name": [["a.safetensors", "b.safetensors"], {}]}},
        "input_order": {"required": ["ckpt_name"]},
        "output": ["MODEL", "CLIP", "VAE"], "display_name": "Load Checkpoint",
        "python_module": "nodes"},
    "TextEncode": {
        "input": {"required": {"text": ["STRING", {"multiline": True, "dynamicPrompts": True}],
                               "clip": ["CLIP", {}]}},
        "input_order": {"required": ["text", "clip"]},
        "output": ["CONDITIONING"], "display_name": "Text Encode", "python_module": "nodes"},
    "Sampler": {
        "input": {"required": {"model": ["MODEL", {}],
                               "seed": ["INT", {"default": 0, "min": 0, "max": 2 ** 64 - 1,
                                                "control_after_generate": True}],
                               "steps": ["INT", {"default": 20, "min": 1, "max": 100}],
                               "cfg": ["FLOAT", {"default": 8.0, "step": 0.1, "round": 0.01}],
                               "sampler_name": [["euler", "heun"], {}],
                               "positive": ["CONDITIONING", {}],
                               "latent": ["LATENT", {}]},
                  "optional": {"denoise": ["FLOAT", {"default": 1.0, "step": 0.01}]}},
        "input_order": {"required": ["model", "seed", "steps", "cfg", "sampler_name",
                                     "positive", "latent"], "optional": ["denoise"]},
        "output": ["LATENT"], "display_name": "Sampler", "python_module": "nodes"},
    "EmptyLatent": {
        "input": {"required": {"width": ["INT", {"default": 512, "min": 16, "step": 8}],
                               "height": ["INT", {"default": 512, "min": 16, "step": 8}],
                               "batch_size": ["INT", {"default": 1, "min": 1}]}},
        "output": ["LATENT"], "display_name": "Empty Latent", "python_module": "nodes"},
    "Decode": {
        "input": {"required": {"samples": ["LATENT", {}], "vae": ["VAE", {}]}},
        "output": ["IMAGE"], "python_module": "nodes"},
    "SaveImage": {
        "input": {"required": {"images": ["IMAGE", {}],
                               "filename_prefix": ["STRING", {"default": "out"}]}},
        "output": [], "output_node": True, "display_name": "Save Image",
        "python_module": "nodes"},
    "LoadImage": {
        "input": {"required": {"image": [["in.png", "other.png"], {"image_upload": True}]}},
        "output": ["IMAGE", "MASK"], "python_module": "nodes"},
    "LoraLoader": {
        "input": {"required": {"model": ["MODEL", {}], "clip": ["CLIP", {}],
                               "lora_name": [["l.safetensors"], {}],
                               "strength": ["FLOAT", {"default": 1.0, "step": 0.01}]}},
        "output": ["MODEL", "CLIP"], "python_module": "nodes"},
    "Upscale": {
        "input": {"required": {"image": ["IMAGE", {}], "method": [["nearest", "bilinear"], {}]}},
        "output": ["IMAGE"], "python_module": "nodes"},
    "SaveClip": {
        "input": {"required": {
            "images": ["IMAGE", {}],
            "format": ["COMFY_DYNAMICCOMBO_V3", {"options": [
                {"key": "mp4", "inputs": {"required": {"crf": ["INT", {"default": 23}]}}},
                {"key": "webp", "inputs": {"required": {"quality": ["INT", {"default": 80}],
                                                        "lossless": ["BOOLEAN", {}]}}}]}]}},
        "output": [], "python_module": "comfy_extras.clip"},
    "Packed": {
        "input": {"required": {"frames": ["IMAGE", {}], "rate": ["INT", {"default": 8}],
                               "loop": ["BOOLEAN", {"default": True}]}},
        "output": ["IMAGE"], "python_module": "custom_nodes.pack"},
    "Painter": {
        "input": {"required": {"mask": ["PAINTER", {}]}}, "output": ["MASK"],
        "python_module": "comfy_extras.paint"},
}


def node(nid, kind, values=None, inputs=(), outputs=(), mode=0, title=None, **extra):
    """A node as the editor saves it. `inputs` are (name, link[, widget])."""
    out = {"id": nid, "type": kind, "mode": mode, "pos": [0, 0], "size": [100, 50],
           "flags": {}, "order": 0, "properties": {},
           "inputs": [{"name": name, "type": "*", "link": link,
                       **({"widget": {"name": name}} if rest and rest[0] else {})}
                      for name, link, *rest in inputs],
           "outputs": [{"name": name, "type": typ, "links": links}
                       for name, typ, links in outputs]}
    if values is not None:
        out["widgets_values"] = values
    if title is not None:
        out["title"] = title
    out.update(extra)
    return out


def graph(nodes, links, **extra):
    return {"id": "0f1e2d3c-0000-4000-8000-000000000001", "revision": 0,
            "last_node_id": max(n["id"] for n in nodes), "last_link_id": len(links),
            "nodes": nodes, "links": links, "groups": [], "config": {},
            "extra": {"ds": {"scale": 1, "offset": [0, 0]}}, "version": 0.4, **extra}


def inputs(prompt):
    return {k: v["inputs"] for k, v in prompt.items()}


NOW = datetime.datetime(2026, 3, 4, 5, 6, 7)


def basic():
    """checkpoint -> encode -> sampler -> decode -> save, a note beside it."""
    return graph([
        node(1, "CheckpointLoader", ["b.safetensors"],
             outputs=[("MODEL", "MODEL", [1]), ("CLIP", "CLIP", [2]), ("VAE", "VAE", [5])]),
        node(2, "TextEncode", ["a cat on a mat // not this\n/* nor this */"],
             inputs=[("clip", 2)], outputs=[("CONDITIONING", "CONDITIONING", [3])]),
        node(3, "Sampler", [42, "randomize", 20, 7.5, "heun", 0.5],
             inputs=[("model", 1), ("positive", 3), ("latent", 4)],
             outputs=[("LATENT", "LATENT", [6])], title="Main sampler"),
        node(4, "EmptyLatent", [512, 768, 1], outputs=[("LATENT", "LATENT", [4])]),
        node(5, "Decode", inputs=[("samples", 6), ("vae", 5)], outputs=[("IMAGE", "IMAGE", [7])]),
        node(6, "SaveImage", ["shots/%date:yyyy-MM-dd%/cat"], inputs=[("images", 7)]),
        node(7, "Note", ["remember to change the prompt"]),
    ], [[1, 1, 0, 3, 0, "MODEL"], [2, 1, 1, 2, 1, "CLIP"], [3, 2, 0, 3, 5, "CONDITIONING"],
        [4, 4, 0, 3, 6, "LATENT"], [5, 1, 2, 5, 1, "VAE"], [6, 3, 0, 5, 0, "LATENT"],
        [7, 5, 0, 6, 0, "IMAGE"]])


def test_widget_values_become_named_inputs_and_links_become_pairs():
    wf = basic()
    assert is_saved_workflow(wf) and not is_saved_workflow({"3": {"class_type": "x"}})
    prompt = convert(wf, DEFS, now=NOW)
    assert inputs(prompt) == {
        "1": {"ckpt_name": "b.safetensors"},
        # The editor strips comments from a prompt text as it queues it.
        "2": {"text": "a cat on a mat \n", "clip": ["1", 1]},
        # The seed's hidden control value is skipped; the optional input last.
        "3": {"seed": 42, "steps": 20, "cfg": 7.5, "sampler_name": "heun", "denoise": 0.5,
              "model": ["1", 0], "positive": ["2", 0], "latent": ["4", 0]},
        "4": {"width": 512, "height": 768, "batch_size": 1},
        "5": {"samples": ["3", 0], "vae": ["1", 2]},
        "6": {"filename_prefix": "shots/2026-03-04/cat", "images": ["5", 0]},
    }
    assert prompt["3"]["class_type"] == "Sampler"
    assert prompt["3"]["_meta"] == {"title": "Main sampler"}
    assert prompt["1"]["_meta"] == {"title": "Load Checkpoint"}


def test_a_widget_turned_into_a_socket_takes_its_link_and_reroutes_primitives_and_set_get_are_followed():
    wf = graph([
        node(1, "CheckpointLoader", ["a.safetensors"],
             outputs=[("MODEL", "MODEL", [1]), ("CLIP", "CLIP", [2]), ("VAE", "VAE", [])]),
        node(8, "Reroute", inputs=[("", 1)], outputs=[("", "MODEL", [8])]),
        node(9, "SetNode", ["clip"], inputs=[("CLIP", 2)], outputs=[("*", "*", [])]),
        node(10, "GetNode", ["clip"], outputs=[("CLIP", "CLIP", [9])]),
        node(2, "TextEncode", ["plain"], inputs=[("clip", 9)],
             outputs=[("CONDITIONING", "CONDITIONING", [3])]),
        node(11, "PrimitiveNode", [30.4, "fixed"], outputs=[("INT", "INT", [10])]),
        node(3, "Sampler", [1, "fixed", 20, 8, "euler", 1],
             inputs=[("model", 8), ("positive", 3), ("latent", 4), ("steps", 10, True),
                     ("cfg", None, True)],
             outputs=[("LATENT", "LATENT", [])]),
        node(4, "EmptyLatent", [512, 512, 1], inputs=[("width", 11, True)],
             outputs=[("LATENT", "LATENT", [4])]),
        node(12, "LoadImage", ["other.png", "image"], outputs=[("IMAGE", "IMAGE", [12])]),
        node(13, "PrimitiveNode", [1024], outputs=[("INT", "INT", [11])]),
    ], [[1, 1, 0, 8, 0, "MODEL"], [8, 8, 0, 3, 0, "MODEL"], [2, 1, 1, 9, 0, "CLIP"],
        [9, 10, 0, 2, 1, "CLIP"], [3, 2, 0, 3, 5, "CONDITIONING"], [4, 4, 0, 3, 6, "LATENT"],
        [10, 11, 0, 3, 2, "INT"], [11, 13, 0, 4, 0, "INT"]])
    prompt = convert(wf, DEFS)
    assert set(prompt) == {"1", "2", "3", "4", "12"}, "virtual nodes never reach the server"
    assert prompt["3"]["inputs"]["model"] == ["1", 0]
    assert prompt["2"]["inputs"]["clip"] == ["1", 1]
    # A primitive's value lands in the widget it feeds, rounded as that widget rounds.
    assert prompt["3"]["inputs"]["steps"] == 30
    assert prompt["4"]["inputs"]["width"] == 1024
    assert prompt["3"]["inputs"]["cfg"] == 8
    # The upload button's saved value is the editor's, never the server's.
    assert prompt["12"]["inputs"] == {"image": "other.png"}


def test_a_muted_node_is_dropped_and_a_bypassed_one_is_joined_across_by_type():
    wf = basic()
    nodes = {n["id"]: n for n in wf["nodes"]}
    # checkpoint -> lora (bypassed) -> sampler / encode; decode -> upscale (muted) -> save
    nodes[20] = node(20, "LoraLoader", ["l.safetensors", 0.8], mode=4,
                     inputs=[("model", 1), ("clip", 2)],
                     outputs=[("MODEL", "MODEL", [21]), ("CLIP", "CLIP", [22])])
    nodes[21] = node(21, "Upscale", ["nearest"], mode=2, inputs=[("image", 7)],
                     outputs=[("IMAGE", "IMAGE", [23])])
    nodes[3]["inputs"][0]["link"] = 21
    nodes[2]["inputs"][0]["link"] = 22
    nodes[6]["inputs"][0]["link"] = 23
    wf["nodes"] = list(nodes.values())
    wf["links"] = [[1, 1, 0, 20, 0, "MODEL"], [2, 1, 1, 20, 1, "CLIP"],
                   [21, 20, 0, 3, 0, "MODEL"], [22, 20, 1, 2, 1, "CLIP"],
                   [3, 2, 0, 3, 5, "CONDITIONING"], [4, 4, 0, 3, 6, "LATENT"],
                   [5, 1, 2, 5, 1, "VAE"], [6, 3, 0, 5, 0, "LATENT"], [7, 5, 0, 21, 0, "IMAGE"],
                   [23, 21, 0, 6, 0, "IMAGE"]]
    prompt = convert(wf, DEFS, now=NOW)
    assert "20" not in prompt and "21" not in prompt
    assert prompt["3"]["inputs"]["model"] == ["1", 0]
    assert prompt["2"]["inputs"]["clip"] == ["1", 1]
    assert "images" not in prompt["6"]["inputs"], "what a muted node fed is fed nothing"


def subgraph_workflow():
    """A subgraph wrapping a sampler and its latent, used twice."""
    sub_id = "5b1c0d2e-0000-4000-8000-0000000000aa"
    sub = {
        "id": sub_id, "version": 1, "revision": 0, "state": {}, "config": {},
        "name": "Sample", "inputNode": {"id": -10}, "outputNode": {"id": -20},
        "inputs": [{"id": "i0", "name": "model", "type": "MODEL", "linkIds": [101]},
                   {"id": "i1", "name": "steps", "type": "INT", "linkIds": [102]},
                   {"id": "i2", "name": "positive", "type": "CONDITIONING", "linkIds": [103]}],
        "outputs": [{"id": "o0", "name": "LATENT", "type": "LATENT", "linkIds": [105]}],
        "widgets": [],
        "nodes": [
            node(3, "Sampler", [7, "fixed", 20, 6, "euler", 1],
                 inputs=[("model", 101), ("positive", 103), ("latent", 104), ("steps", 102, True)],
                 outputs=[("LATENT", "LATENT", [105])]),
            node(4, "EmptyLatent", [256, 256, 2], outputs=[("LATENT", "LATENT", [104])]),
        ],
        "links": [
            {"id": 101, "origin_id": -10, "origin_slot": 0, "target_id": 3, "target_slot": 0,
             "type": "MODEL"},
            {"id": 102, "origin_id": -10, "origin_slot": 1, "target_id": 3, "target_slot": 3,
             "type": "INT"},
            {"id": 103, "origin_id": -10, "origin_slot": 2, "target_id": 3, "target_slot": 1,
             "type": "CONDITIONING"},
            {"id": 104, "origin_id": 4, "origin_slot": 0, "target_id": 3, "target_slot": 2,
             "type": "LATENT"},
            {"id": 105, "origin_id": 3, "origin_slot": 0, "target_id": -20, "target_slot": 0,
             "type": "LATENT"},
        ],
    }
    wf = graph([
        node(1, "CheckpointLoader", ["a.safetensors"],
             outputs=[("MODEL", "MODEL", [1, 11]), ("CLIP", "CLIP", [2]), ("VAE", "VAE", [5])]),
        node(2, "TextEncode", ["x"], inputs=[("clip", 2)],
             outputs=[("CONDITIONING", "CONDITIONING", [3, 13])]),
        node(10, sub_id, [33], inputs=[("model", 1), ("positive", 3)],
             outputs=[("LATENT", "LATENT", [6])]),
        node(11, sub_id, [], inputs=[("model", 11), ("positive", 13)],
             outputs=[("LATENT", "LATENT", [])], title="Second pass"),
        node(5, "Decode", inputs=[("samples", 6), ("vae", 5)], outputs=[("IMAGE", "IMAGE", [7])]),
        node(6, "SaveImage", ["out"], inputs=[("images", 7)]),
    ], [[1, 1, 0, 10, 0, "MODEL"], [11, 1, 0, 11, 0, "MODEL"], [2, 1, 1, 2, 1, "CLIP"],
        [3, 2, 0, 10, 2, "CONDITIONING"], [13, 2, 0, 11, 2, "CONDITIONING"],
        [5, 1, 2, 5, 1, "VAE"], [6, 10, 0, 5, 0, "LATENT"], [7, 5, 0, 6, 0, "IMAGE"]],
        definitions={"subgraphs": [sub]})
    return wf


def test_subgraphs_are_flattened_with_the_editors_ids_and_their_node_values():
    prompt = convert(subgraph_workflow(), DEFS)
    assert set(prompt) == {"1", "2", "10:3", "10:4", "11:3", "11:4", "5", "6"}
    assert prompt["10:3"]["inputs"] == {
        "seed": 7, "steps": 33, "cfg": 6, "sampler_name": "euler", "denoise": 1,
        "model": ["1", 0], "positive": ["2", 0], "latent": ["10:4", 0]}
    # No value saved on the second subgraph node: the inner widget's own.
    assert prompt["11:3"]["inputs"]["steps"] == 20
    assert prompt["11:3"]["inputs"]["latent"] == ["11:4", 0]
    assert prompt["5"]["inputs"]["samples"] == ["10:3", 0]


def test_values_saved_by_name_and_dynamic_combos_and_custom_nodes():
    wf = graph([
        node(1, "LoadImage", ["in.png", "image"], outputs=[("IMAGE", "IMAGE", [1, 2])]),
        node(2, "SaveClip", ["webp", 90, True], inputs=[("images", 1)]),
        node(3, "Packed", {"rate": 12, "loop": False, "preview": {"hidden": True}},
             inputs=[("frames", 2)]),
    ], [[1, 1, 0, 2, 0, "IMAGE"], [2, 1, 0, 3, 0, "IMAGE"]])
    prompt = convert(wf, DEFS)
    # The chosen option's widgets follow it, named under it.
    assert prompt["2"]["inputs"] == {"format": "webp", "format.quality": 90,
                                     "format.lossless": True, "images": ["1", 0]}
    assert prompt["3"]["inputs"] == {"rate": 12, "loop": False, "frames": ["1", 0]}


@pytest.mark.parametrize("change, node_id, kind, words", [
    (lambda wf: wf["nodes"].append(node(30, "Missing", [1])), "30", "Missing",
     "no node of this type"),
    (lambda wf: wf["nodes"][1].update(widgets_values=["a {red|blue} cat"]), "2", "TextEncode",
     "random"),
    (lambda wf: wf["nodes"].append(node(31, "Painter", [])), "31", "Painter", "PAINTER"),
    (lambda wf: wf["nodes"].append(node(32, "Packed", [1, True, "extra"])), "32", "Packed",
     "3 widget value(s) where its definition has 2"),
    (lambda wf: wf["nodes"][4]["inputs"][0].update(link=99), "5", "Decode",
     "link 99"),
    (lambda wf: wf["nodes"][5].update(widgets_values=["%Sampler.seed%"]), "6", "SaveImage",
     "another node's widget"),
])
def test_what_cannot_be_converted_exactly_is_refused_naming_the_node(change, node_id, kind, words):
    wf = basic()
    change(wf)
    with pytest.raises(Refused) as caught:
        convert(wf, DEFS, now=NOW)
    exc = caught.value
    assert (exc.node_id, exc.node_type) == (node_id, kind)
    assert words in str(exc) and f"#{node_id}" in str(exc)


def test_a_subgraph_node_with_values_on_legacy_promoted_widgets_is_refused():
    wf = subgraph_workflow()
    wf["nodes"][2]["properties"]["proxyWidgets"] = [["3", "steps"]]
    with pytest.raises(Refused) as caught:
        convert(wf, DEFS)
    assert caught.value.node_id == "10" and "proxyWidgets" in caught.value.reason
    wf["nodes"][2]["widgets_values"] = []
    assert convert(wf, DEFS)["10:3"]["inputs"]["steps"] == 20


def test_a_bypassed_node_feeding_an_untyped_input_passes_on_its_input_that_fits_its_output():
    defs = {**DEFS,
            "Swap": {"input": {"required": {"a": ["LATENT", {}], "b": ["IMAGE", {}]}},
                     "output": ["IMAGE", "LATENT"], "python_module": "nodes"},
            "Sink": {"input": {}, "output": [], "python_module": "nodes"}}
    sink = node(3, "Sink", inputs=[("x", 3)])
    del sink["inputs"][0]["type"]     # an input the definition no longer has, saved untyped
    wf = graph([
        node(1, "EmptyLatent", [64, 64, 1], outputs=[("LATENT", "LATENT", [1])]),
        node(4, "LoadImage", ["in.png", "image"], outputs=[("IMAGE", "IMAGE", [2])]),
        node(2, "Swap", mode=4, inputs=[("a", 1), ("b", 2)],
             outputs=[("IMAGE", "IMAGE", []), ("LATENT", "LATENT", [3])]),
        sink,
    ], [[1, 1, 0, 2, 0, "LATENT"], [2, 4, 0, 2, 1, "IMAGE"], [3, 2, 1, 3, 0, "LATENT"]])
    # Input 1 (IMAGE) does not fit output 1 (LATENT); the first input that does is taken.
    assert convert(wf, defs)["3"]["inputs"] == {"x": ["1", 0]}


def test_inner_ids_a_root_node_already_has_are_renumbered_as_the_editor_does():
    """The editor gives an inner node whose id is taken the next free id after
    the graph's last node id, when it loads the graph, before it exports."""
    wf = subgraph_workflow()
    save = wf["nodes"][5]
    save["id"] = 4                                    # the inner latent's id
    wf["links"][-1][3] = 4
    wf["nodes"][2]["properties"]["proxyWidgets"] = [["-1", "steps"], ["4", "width"]]
    wf["nodes"][2]["widgets_values"] = []
    prompt = convert(wf, DEFS)
    assert set(prompt) == {"1", "2", "10:3", "10:12", "11:3", "11:12", "5", "4"}
    assert prompt["10:3"]["inputs"]["latent"] == ["10:12", 0]
    assert prompt["4"]["class_type"] == "SaveImage"
    assert wf["definitions"]["subgraphs"][0]["nodes"][1]["id"] == 4, "the input is not changed"


VHS_DEFS = {
    **DEFS,
    "VHS_VideoCombine": {
        "input": {"required": {
            "images": ["IMAGE"], "frame_rate": ["FLOAT", {"default": 8, "min": 1, "step": 1}],
            "filename_prefix": ["STRING", {"default": "AnimateDiff"}],
            "format": [["image/gif", "video/h264-mp4"], {"formats": {
                "video/h264-mp4": [["pix_fmt", ["yuv420p", "yuv420p10le"]],
                                   ["crf", "INT", {"default": 19, "min": 0, "max": 100}],
                                   ["save_metadata", "BOOLEAN", {"default": True}]]}}],
            "save_output": ["BOOLEAN", {"default": True}]}},
        "input_order": {"required": ["images", "frame_rate", "filename_prefix", "format",
                                     "save_output"]},
        "output": ["VHS_FILENAMES"], "python_module": "custom_nodes.vhs"},
    "VHS_LoadAudio": {
        "input": {"required": {"audio_file": ["STRING", {"default": "input/"}]},
                  "optional": {"seek_seconds": ["FLOAT", {"default": 0,
                                                          "widgetType": "VHSTIMESTAMP"}],
                               "duration": ["FLOAT", {"default": 0,
                                                      "widgetType": "VHSTIMESTAMP"}]}},
        "output": ["AUDIO"], "python_module": "custom_nodes.vhs"},
    "VHS_BatchManager": {"input": {"required": {"frames_per_batch": ["INT", {"default": 16}]}},
                         "output": ["VHS_BatchManager"], "python_module": "custom_nodes.vhs"},
    "Dial": {"input": {"required": {"turn": ["FLOAT", {"widgetType": "KNOB"}]}},
             "output": ["FLOAT"], "python_module": "custom_nodes.dials"},
    "PreviewAudio": {"input": {"required": {"audio": ["AUDIO", {}]}}, "output": [],
                     "python_module": "nodes"},
    "Grown": {"input": {"required": {"image": ["IMAGE"], "color": ["STRING", {"default": "0"}]},
                        "optional": {"device": [["cpu", "gpu"], {"default": "cpu"}]}},
              "output": ["IMAGE"], "python_module": "custom_nodes.grown"},
}


def video_workflow(values):
    return graph([
        node(1, "LoadImage", ["in.png", "image"], outputs=[("IMAGE", "IMAGE", [1])]),
        node(2, "VHS_VideoCombine", values, inputs=[("images", 1)]),
    ], [[1, 1, 0, 2, 0, "IMAGE"]])


def test_a_video_save_node_gets_the_widgets_its_chosen_format_adds():
    """Its script saves values by name and adds the chosen format's widgets
    after `format`; the editor sends them, with defaults for any not saved."""
    prompt = convert(video_workflow({
        "frame_rate": 24, "loop_count": 0, "filename_prefix": "clips/%date:yyyy%/a",
        "format": "video/h264-mp4", "pix_fmt": "yuv420p10le", "crf": 30,
        "save_image": False, "videopreview": {"hidden": False}}), VHS_DEFS, now=NOW)
    assert prompt["2"]["inputs"] == {
        "images": ["1", 0], "frame_rate": 24, "filename_prefix": "clips/2026/a",
        "format": "video/h264-mp4", "pix_fmt": "yuv420p10le", "crf": 30,
        "save_metadata": True, "save_output": False}
    gif = convert(video_workflow({"format": "image/gif"}), VHS_DEFS, now=NOW)
    assert set(gif["2"]["inputs"]) == {"images", "frame_rate", "filename_prefix", "format",
                                       "save_output"}


def test_widgets_custom_scripts_add_or_reshape_are_converted_or_refused_never_dropped():
    wf = graph([node(1, "VHS_LoadAudio", {"audio_file": "a.wav", "seek_seconds": 1.5,
                                          "duration": 5})], [])
    assert convert(wf, VHS_DEFS)["1"]["inputs"] == {
        "audio_file": "a.wav", "seek_seconds": 1.5, "duration": 5}
    # A player an older editor kept as a slot is neither saved nor sent.
    preview = node(2, "PreviewAudio", [], inputs=[("audio", 1), ("audioUI", None, True)])
    wf = graph([node(1, "VHS_LoadAudio", {"audio_file": "a.wav"},
                     outputs=[("AUDIO", "AUDIO", [1])]), preview], [[1, 1, 0, 2, 0, "AUDIO"]])
    assert convert(wf, VHS_DEFS)["2"]["inputs"] == {"audio": ["1", 0]}
    # A custom definition that grew an input since the save: its default.
    wf = graph([node(1, "LoadImage", ["in.png", "image"], outputs=[("IMAGE", "IMAGE", [1])]),
                node(2, "Grown", ["255, 0, 0"], inputs=[("image", 1)])],
               [[1, 1, 0, 2, 0, "IMAGE"]])
    assert convert(wf, VHS_DEFS)["2"]["inputs"] == {
        "image": ["1", 0], "color": "255, 0, 0", "device": "cpu"}


@pytest.mark.parametrize("workflow, node_id, words", [
    (video_workflow([8, 0, "a", "video/h264-mp4", False, True]), "2", "saved by position"),
    (video_workflow({"format": "image/gif", "force_size": "Disabled"}), "2", "force_size"),
    (graph([node(1, "VHS_BatchManager", {"frames_per_batch": 4})], []), "1", "rework"),
    (graph([node(1, "Dial", [0.5])], []), "1", "KNOB"),
    (graph([node(3, "PrimitiveNode", [60, "fixed"], outputs=[("INT", "INT", [2])]),
            node(1, "LoadImage", ["in.png", "image"], outputs=[("IMAGE", "IMAGE", [1])]),
            node(2, "VHS_VideoCombine", {"format": "video/h264-mp4", "crf": 19},
                 inputs=[("images", 1), ("crf", 2, True)])],
           [[1, 1, 0, 2, 0, "IMAGE"], [2, 3, 0, 2, 1, "INT"]]), "3", "'crf'"),
])
def test_what_a_custom_script_does_that_is_not_modelled_is_refused(workflow, node_id, words):
    with pytest.raises(Refused) as caught:
        convert(workflow, VHS_DEFS, now=NOW)
    assert caught.value.node_id == node_id and words in str(caught.value)


GROUPS = {"pair": {"nodes": [{"type": "EmptyLatent"}, {"type": "Decode"}], "links": [],
                   "external": []}}


def test_a_group_the_graph_defines_and_never_uses_changes_nothing():
    """The editor exports the same prompt with and without the definition."""
    wf = basic()
    wf["extra"]["groupNodes"] = GROUPS
    assert convert(wf, DEFS, now=NOW) == convert(basic(), DEFS, now=NOW)


@pytest.mark.parametrize("kind", ["workflow>pair", "workflow/pair"])
@pytest.mark.parametrize("mode", [0, 2, 4])
def test_a_legacy_group_node_is_refused_naming_it_whatever_its_mode(kind, mode):
    """The editor turns a group node into a subgraph as it loads the graph,
    muted and bypassed ones too, and numbers the result itself."""
    wf = basic()
    wf["extra"]["groupNodes"] = GROUPS
    wf["nodes"].append(node(40, kind, [512, 512, 1], mode=mode, title="Latent pair"))
    with pytest.raises(Refused) as caught:
        convert(wf, DEFS, now=NOW)
    exc = caught.value
    assert (exc.node_id, exc.node_type, exc.title) == ("40", kind, "Latent pair")
    assert "legacy group node" in exc.reason and "#40" in str(exc)


def test_a_legacy_group_node_inside_a_subgraph_is_refused_naming_it_and_the_subgraph():
    wf = subgraph_workflow()
    wf["extra"]["groupNodes"] = GROUPS
    wf["definitions"]["subgraphs"][0]["nodes"].append(node(41, "workflow>pair", []))
    with pytest.raises(Refused) as caught:
        convert(wf, DEFS)
    exc = caught.value
    assert (exc.node_id, exc.node_type) == ("41", "workflow>pair")
    assert "legacy group node" in exc.reason and "'Sample'" in exc.reason


def test_group_definitions_that_are_not_a_map_are_refused():
    wf = basic()
    wf["extra"]["groupNodes"] = ["pair"]
    with pytest.raises(Refused) as caught:
        convert(wf, DEFS, now=NOW)
    assert "groupNodes" in caught.value.reason
