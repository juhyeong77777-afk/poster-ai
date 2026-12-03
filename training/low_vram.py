"""Shared opt-in 4-bit loading for text LoRA experiments."""
def load_trainable(model_id, quantized=False, prior_adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required; no model trained.')
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    opts = dict(torch_dtype=dtype, trust_remote_code=False)
    if quantized:
        opts.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype), device_map={'':0})
    model = AutoModelForCausalLM.from_pretrained(model_id, **opts)
    if quantized:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant':False})
    if prior_adapter is not None:
        model = PeftModel.from_pretrained(model, str(prior_adapter), is_trainable=True)
    else:
        model = get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,
            target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    model.config.use_cache=False
    return model,dtype
