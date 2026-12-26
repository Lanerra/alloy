"""Configuration for the Alloy preview decoder."""
from transformers import PretrainedConfig


class AlloyConfig(PretrainedConfig):
    model_type = "alloy"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, vocab_size=32768, hidden_size=768, num_hidden_layers=16,
                 num_attention_heads=12, intermediate_size=2048, conv_size=1152,
                 field_size=32, field_layers=(1, 3, 6, 7, 10, 11, 13, 14),
                 attention_layers=(4, 8, 15), max_position_embeddings=8192,
                 rope_theta=500000.0, use_cache=True, swa_layers=(), v1_resid=False, **kwargs):
        kwargs.setdefault("bos_token_id", 0)
        kwargs.setdefault("pad_token_id", 2)
        kwargs.setdefault("eos_token_id", [9, 4, 0])
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.conv_size = conv_size
        self.field_size = field_size
        self.field_layers = list(field_layers)
        self.attention_layers = list(attention_layers)
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.use_cache = use_cache
        self.swa_layers = list(swa_layers)
        self.v1_resid = v1_resid
