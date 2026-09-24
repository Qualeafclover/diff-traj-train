from transformers import AutoTokenizer


def pretrained_auto_tokenizer(
        pretrained_model_name_or_path: str, **kwargs
    ):
    return AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path,
        **kwargs
    )
