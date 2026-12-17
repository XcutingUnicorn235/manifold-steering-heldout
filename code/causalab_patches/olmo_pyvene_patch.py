

# 12-08 second model family: register OLMo-2 with pyvene using Llama's module/dimension maps (same module names:
# model.layers[i], self_attn, mlp). Only added if pyvene does not already know the class.
try:
    import pyvene.models.intervenable_modelcard as _pvcard
    from transformers.models.llama import modeling_llama as _ml
    from transformers.models.olmo2 import modeling_olmo2 as _mo2
    for _a, _b in [(_mo2.Olmo2ForCausalLM, _ml.LlamaForCausalLM), (_mo2.Olmo2Model, _ml.LlamaModel)]:
        if _a not in _pvcard.type_to_module_mapping:
            _pvcard.type_to_module_mapping[_a] = _pvcard.type_to_module_mapping[_b]
            _pvcard.type_to_dimension_mapping[_a] = _pvcard.type_to_dimension_mapping[_b]
            print("olmo_pyvene_patch: registered", _a.__name__)
except Exception as _e:  # noqa: BLE001
    print("olmo_pyvene_patch failed:", _e)
