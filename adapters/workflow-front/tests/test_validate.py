"""A prompt the workflow server would certainly refuse, found before the card
moves for it, in the shapes the server's own validation answers."""

from __future__ import annotations

import copy

from workflow_front.validate import type_fits, validate

MODELS = [f"m{i}.safetensors" for i in range(21)]

DEFS = {
    "UNETLoader": {"input": {"required": {"unet_name": [MODELS, {}]}},
                   "output": ["MODEL"], "output_node": False},
    "LoraLoader": {"input": {"required": {"model": ["MODEL", {}],
                                          "lora_name": [["None", "l.safetensors"], {}]}},
                   "output": ["MODEL"], "output_node": False},
    "Sampler": {"input": {"required": {"model": ["MODEL", {}], "seed": ["INT", {"min": 0}],
                                       "sampler_name": [["euler", "heun"], {}]},
                          "optional": {"noise": ["LATENT,NOISE", {}]}},
                "output": ["LATENT"], "output_node": False},
    "Decode": {"input": {"required": {"samples": ["LATENT", {}]}},
               "output": ["IMAGE"], "output_node": False},
    "SaveImage": {"input": {"required": {"images": ["IMAGE", {}]}},
                  "output": [], "output_node": True},
    "Preview": {"input": {"required": {"anything": ["*", {}]}}, "output": [], "output_node": True},
    "LoadImage": {"input": {"required": {"image": [["in.png"], {"image_upload": True}]}},
                  "output": ["IMAGE", "MASK"], "output_node": False},
    "Switch": {"input": {"required": {"format": ["COMFY_DYNAMICCOMBO_V3", {"options": []}]}},
               "output": ["IMAGE"], "output_node": False},
    "Note": {"input": {}, "output": [], "output_node": False},
    "SaveVideo": {"input": {"required": {"images": ["IMAGE", {}],
                                         "format": ["COMFY_DYNAMICCOMBO_V3", {"options": []}]},
                            "optional": {"audio": ["*", {}]}},
                  "output": ["STRING"], "output_node": True},
}
ROUTES = {"/object_info": DEFS, "/models/diffusion_models": MODELS,
          "/models/loras": ["l.safetensors"]}

GOOD = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "m3.safetensors"}},
    "2": {"class_type": "Sampler", "inputs": {"model": ["1", 0], "seed": 5,
                                              "sampler_name": "euler"}},
    "3": {"class_type": "Decode", "inputs": {"samples": ["2", 0]}},
    "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0]}},
}


def bad(**changes):
    prompt = copy.deepcopy(GOOD)
    for path, value in changes.items():
        node, name = path.split("__")
        if value is None:
            del prompt[node]["inputs"][name]
        else:
            prompt[node]["inputs"][name] = value
    return prompt


def test_a_good_prompt_passes():
    assert validate(GOOD, ROUTES).ok
    assert validate(GOOD, ROUTES).node_errors == {}


def test_a_model_not_installed_is_refused_as_the_server_words_it():
    verdict = validate(bad(**{"1__unet_name": "flux1-dev.safetensors"}), ROUTES)
    assert not verdict.ok
    assert verdict.body() == {
        "error": {"type": "prompt_outputs_failed_validation",
                  "message": "Prompt outputs failed validation", "details": "",
                  "extra_info": {}},
        "node_errors": {"1": {
            "errors": [{"type": "value_not_in_list", "message": "Value not in list",
                        "details": "unet_name: 'flux1-dev.safetensors' not in (list of length 21)",
                        "extra_info": {"input_name": "unet_name", "input_config": None,
                                       "received_value": "flux1-dev.safetensors"}}],
            "dependent_outputs": ["4"], "class_type": "UNETLoader"}}}


def test_a_short_model_list_is_named_and_placeholders_do_not_hide_it():
    prompt = bad(**{"2__model": ["5", 0]})
    prompt["5"] = {"class_type": "LoraLoader", "inputs": {"model": ["1", 0], "lora_name": "x"}}
    err = validate(prompt, ROUTES).node_errors["5"]["errors"][0]
    assert err["details"] == "lora_name: 'x' not in ['None', 'l.safetensors']"
    assert err["extra_info"]["input_config"] == [["None", "l.safetensors"], {}]
    prompt["5"]["inputs"]["lora_name"] = {"__value__": "None"}
    assert validate(prompt, ROUTES).ok


def test_combos_a_hook_or_an_upload_may_overrule_are_left_to_the_server():
    # sampler_name is not a list of model files; the image may be an upload
    # the front holds; and with no model lists nothing is a file list.
    assert validate(bad(**{"2__sampler_name": "dpmpp"}), ROUTES).ok
    prompt = bad(**{"3__samples": ["2", 0]})
    prompt["4"]["inputs"]["images"] = ["6", 0]
    prompt["6"] = {"class_type": "LoadImage", "inputs": {"image": "uploaded.png"}}
    assert validate(prompt, ROUTES).ok
    assert validate(bad(**{"1__unet_name": "gone"}), {"/object_info": DEFS}).ok


def test_a_missing_required_input_is_refused():
    verdict = validate(bad(**{"2__seed": None}), ROUTES)
    assert not verdict.ok
    assert verdict.node_errors["2"]["errors"] == [{
        "type": "required_input_missing", "message": "Required input is missing",
        "details": "seed", "extra_info": {"input_name": "seed"}}]
    assert verdict.node_errors["2"]["dependent_outputs"] == ["4"]
    # Optional inputs may be left out.
    assert "noise" not in GOOD["2"]["inputs"] and validate(GOOD, ROUTES).ok


def test_a_link_to_nothing_raises_where_the_server_raises():
    verdict = validate(bad(**{"2__model": ["99", 0]}), ROUTES)
    assert not verdict.ok
    err = verdict.node_errors["2"]["errors"][0]
    assert err["type"] == "exception_during_inner_validation"
    assert err["details"] == "'99'" and err["extra_info"]["exception_type"] == "KeyError"
    assert err["extra_info"]["linked_node"] == ["2", 0]

    out_of_range = validate(bad(**{"4__images": ["3", 1]}), ROUTES)
    err = out_of_range.node_errors["4"]["errors"][0]
    assert err["type"] == "exception_during_validation"
    assert err["details"] == "tuple index out of range"
    assert validate(bad(**{"4__images": ["3", -1]}), ROUTES).ok, "Python indexes from the end"

    short = validate(bad(**{"3__samples": ["2"]}), ROUTES)
    assert short.node_errors["3"]["errors"][0]["type"] == "bad_linked_input"


def test_a_link_of_the_wrong_type_is_refused_by_the_servers_rules():
    verdict = validate(bad(**{"3__samples": ["1", 0]}), ROUTES)
    assert verdict.node_errors["3"]["errors"][0]["details"] == \
        "samples, received_type(MODEL) mismatch input_type(LATENT)"
    prompt = bad(**{"2__noise": ["2", 0]})
    prompt["2"]["inputs"]["noise"] = ["5", 0]
    prompt["5"] = {"class_type": "Sampler", "inputs": dict(GOOD["2"]["inputs"])}
    assert validate(prompt, ROUTES).ok, "LATENT feeds LATENT,NOISE"
    prompt = copy.deepcopy(GOOD)
    prompt["5"] = {"class_type": "Preview", "inputs": {"anything": ["1", 0]}}
    assert validate(prompt, ROUTES).ok
    assert type_fits("*", "IMAGE") and type_fits("IMAGE,MASK", "MASK")
    assert type_fits("ANY", "IMAGE") and type_fits("COMFY_MATCHTYPE_V3", "IMAGE")
    assert type_fits(["a", "b"], "COMBO") and not type_fits(["a"], ["b"])
    assert not type_fits("IMAGE", "MASK") and not type_fits("IMAGE,LATENT", "MASK,MODEL")


def test_one_good_output_is_enough_and_its_neighbours_errors_ride_along():
    prompt = bad(**{"1__unet_name": "gone"})
    prompt["5"] = {"class_type": "LoadImage", "inputs": {"image": "in.png"}}
    prompt["6"] = {"class_type": "SaveImage", "inputs": {"images": ["5", 0]}}
    verdict = validate(prompt, ROUTES)
    assert verdict.ok and list(verdict.node_errors) == ["1"]


def test_no_output_nodes_is_refused():
    prompt = {"1": GOOD["1"]}
    assert validate(prompt, ROUTES).body() == {
        "error": {"type": "prompt_no_outputs", "message": "Prompt has no outputs",
                  "details": "", "extra_info": {}}, "node_errors": {}}
    assert not validate(GOOD, ROUTES, targets=["1"]).ok
    assert validate(GOOD, ROUTES, targets=["4"]).ok
    assert validate(GOOD, ROUTES, targets="4") is None


def test_what_the_server_might_reshape_or_swap_is_not_judged():
    # A dynamic node is taken as valid and not walked past.
    prompt = bad(**{"1__unet_name": "gone"})
    prompt["5"] = {"class_type": "Switch", "inputs": {"format": "x", "format.a": ["3", 0]}}
    prompt["4"]["inputs"]["images"] = ["5", 0]
    assert validate(prompt, ROUTES).ok
    # A class the snapshot does not know, a stub definition, no definitions.
    unknown = {**bad(**{"2__seed": None}), "9": {"class_type": "Gone", "inputs": {}}}
    assert validate(unknown, ROUTES) is None
    stub = {"/object_info": {**DEFS, "Decode": {"name": "Decode"}}}
    assert validate(bad(**{"2__seed": None}), stub) is None
    assert validate(GOOD, {}) is None
    # A node without inputs is the server's to fail.
    assert validate({**GOOD, "3": {"class_type": "Decode"}}, ROUTES).ok

THROUGH = {**ROUTES, "/object_info": {**DEFS, "Through": {
    "input": {"required": {"images": ["*", {}],
                           "format": ["COMFY_DYNAMICCOMBO_V3", {"options": []}]}},
    "output": ["IMAGE"], "output_node": False}}}


def video(images):
    """GOOD with its output swapped for one the walk cannot judge."""
    prompt = copy.deepcopy(GOOD)
    prompt["4"] = {"class_type": "SaveVideo",
                   "inputs": {"images": images, "format": "mp4", "format.crf": 19}}
    return prompt


def test_links_are_followed_through_a_node_left_to_the_server():
    # A good prompt behind it passes; its own values are never judged.
    verdict = validate(video(["3", 0]), ROUTES)
    assert verdict.ok and verdict.node_errors == {}
    prompt = video(["3", 0])
    prompt["4"]["inputs"]["audio"] = ["1", 0]
    assert validate(prompt, ROUTES).ok, "no type is held against a node left to the server"

    # The output itself links to a node not in the prompt.
    verdict = validate(video(["130", 0]), ROUTES)
    assert not verdict.ok
    err = verdict.node_errors["4"]["errors"][0]
    assert err["type"] == "exception_during_validation"
    assert err["details"] == "'130'" and err["extra_info"]["exception_type"] == "KeyError"

    # A slot the source does not have, behind two nodes left to the server.
    prompt = video(["5", 0])
    prompt["5"] = {"class_type": "Through", "inputs": {"images": ["3", 1], "format": "x"}}
    verdict = validate(prompt, THROUGH)
    assert not verdict.ok
    err = verdict.node_errors["5"]["errors"][0]
    assert err["type"] == "exception_during_inner_validation"
    assert err["details"] == "tuple index out of range"
    assert err["extra_info"]["exception_type"] == "IndexError"
    assert err["extra_info"]["linked_node"] == ["5", 0]

    # A file missing upstream fails the output, attached where it lies.
    prompt = video(["3", 0])
    prompt["2"]["inputs"]["model"] = ["5", 0]
    prompt["5"] = {"class_type": "LoraLoader",
                   "inputs": {"model": ["1", 0], "lora_name": "cowgirl-side-2"}}
    verdict = validate(prompt, ROUTES)
    assert not verdict.ok
    assert list(verdict.node_errors) == ["5"]
    assert verdict.node_errors["5"]["errors"][0]["type"] == "value_not_in_list"
    assert verdict.node_errors["5"]["dependent_outputs"] == ["4"]

    # A missing input or a bad type behind it, too.
    prompt = video(["3", 0])
    del prompt["2"]["inputs"]["seed"]
    assert validate(prompt, ROUTES).node_errors["2"]["errors"][0]["type"] == \
        "required_input_missing"
    prompt = video(["3", 0])
    prompt["3"]["inputs"]["samples"] = ["1", 0]
    assert validate(prompt, ROUTES).node_errors["3"]["errors"][0]["type"] == \
        "return_type_mismatch"


def test_a_link_raising_inside_a_node_left_to_the_server_lands_on_it():
    # Behind a judged node, the raise is put on the node left to the server.
    prompt = copy.deepcopy(GOOD)
    prompt["3"] = {"class_type": "Through", "inputs": {"images": ["99", 0], "format": "x"}}
    verdict = validate(prompt, THROUGH)
    assert not verdict.ok
    err = verdict.node_errors["3"]["errors"][0]
    assert err["type"] == "exception_during_inner_validation"
    assert err["details"] == "'99'" and err["extra_info"]["exception_type"] == "KeyError"
    assert err["extra_info"]["linked_node"] == ["3", 0]
    # A bad link shape under a declared name is refused as the server words it.
    prompt["3"]["inputs"]["images"] = ["2"]
    err = validate(prompt, THROUGH).node_errors["3"]["errors"][0]
    assert err["type"] == "bad_linked_input"
    # A dynamic input's own links are reshaped by the server: not followed.
    prompt["3"]["inputs"] = {"images": ["2", 0], "format": ["99", 0]}
    assert validate(prompt, THROUGH).ok
