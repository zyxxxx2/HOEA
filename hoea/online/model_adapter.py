"""Explicit model-family adaptation for text-only fixed-input diagnostics."""
def model_class(transformers, family):
    name = 'Qwen3_5ForConditionalGeneration' if family == 'qwen35' else 'AutoModelForCausalLM'
    cls = getattr(transformers, name, None)
    if cls is None:
        raise RuntimeError('Installed transformers lacks ' + name + '; check the remote environment before loading weights')
    return cls


def context_window(config):
    text = getattr(config, 'text_config', None)
    return (text if text is not None else config).max_position_embeddings


def render_prompt(tokenizer, messages, family):
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    if family == 'qwen35':
        kwargs['enable_thinking'] = False
    prompt = tokenizer.apply_chat_template(messages, **kwargs)
    if family == 'qwen35' and not prompt.endswith('<think>\n\n</think>\n\n'):
        raise ValueError('Qwen3.5 template did not render the frozen non-thinking prefix')
    return prompt


def input_device(model):
    device = model.get_input_embeddings().weight.device
    if str(device) == 'meta':
        raise RuntimeError('Input embeddings offloaded to meta; use GPU-resident loading for this experiment')
    return device
