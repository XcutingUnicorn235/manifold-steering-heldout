# 12-11 fix1211 third model family: register Phi-3/Phi-4 (Phi3ForCausalLM) with pyvene using Llama's module/dimension maps (same
# module names: model.layers[i], self_attn.o_proj, mlp.down_proj). Only the block output (model.layers[i]) is intervened on here.
try:
    import pyvene.models.intervenable_modelcard as _pvcard
    from transformers.models.llama import modeling_llama as _ml
    from transformers.models.phi3 import modeling_phi3 as _mp3
    for _a, _b in [(_mp3.Phi3ForCausalLM, _ml.LlamaForCausalLM), (_mp3.Phi3Model, _ml.LlamaModel)]:
        if _a not in _pvcard.type_to_module_mapping:
            _pvcard.type_to_module_mapping[_a] = _pvcard.type_to_module_mapping[_b]
            _pvcard.type_to_dimension_mapping[_a] = _pvcard.type_to_dimension_mapping[_b]
            print("phi4_pyvene_patch: registered", _a.__name__)
except Exception as _e:  # noqa: BLE001
    print("phi4_pyvene_patch failed:", _e)
