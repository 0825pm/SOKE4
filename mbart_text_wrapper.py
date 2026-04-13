"""
mBart Text Encoder Wrapper for LG-Tok Sign Language Adaptation.

Matches LG-Tok's TextEmbedding interface:
    forward(raw_text) → (encoded [B, Nt, D], attention_mask [B, Nt])

Handles multilingual text by embedding language tag in the text string:
    "en_XX|||The person signs hello"
    "zh_CN|||一个人在打手语"
    "de_DE|||Eine Person gebärdet"

The wrapper parses the tag, strips it, and corrects the mBart language token.
If no tag is found, defaults to en_XX.

Usage in LG-Tok's Tokenizer:
    self.text_model = MBartTextWrapper(mbart_path, max_length)
    text_feat, text_mask = self.text_model(texts)  # texts may contain lang tags
"""

import os
import torch
import torch.nn as nn
from transformers import MBartModel, MBartTokenizer


# Language tag separator — chosen to be unlikely in natural text
LANG_SEP = "|||"

LANG_MAP = {
    'how2sign': 'en_XX',
    'csl': 'zh_CN',
    'phoenix': 'de_DE',
}


def tag_text(text: str, src: str) -> str:
    """Prepend language tag to text string for multilingual batching."""
    lang = LANG_MAP.get(src, 'en_XX')
    return f"{lang}{LANG_SEP}{text}"


def parse_tagged_text(tagged: str):
    """Parse language tag from text. Returns (lang_code, clean_text)."""
    if LANG_SEP in tagged:
        lang, text = tagged.split(LANG_SEP, 1)
        return lang.strip(), text.strip()
    return 'en_XX', tagged


class MBartTextWrapper(nn.Module):
    """
    Frozen mBart encoder as text feature extractor for LG-Tok.
    
    Drop-in replacement for LlamaModelWrapper / CLIPTextWrapper.
    Outputs: (B, Nt, D=1024), (B, Nt) bool mask
    """
    
    def __init__(self, mbart_path="deps/mbart-h2s-csl-phoenix", max_length=128):
        super().__init__()
        
        self.tokenizer = MBartTokenizer.from_pretrained(mbart_path, legacy=True)
        mbart = MBartModel.from_pretrained(mbart_path)
        self.encoder = mbart.encoder
        self.embed_dim = mbart.config.d_model  # 1024
        self.max_length = max_length
        
        # Freeze
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
    
    def _correct_lang_tokens(self, input_ids, token_lengths, lang_codes):
        """Set the last non-pad token to the correct language ID for each sample."""
        B = input_ids.shape[0]
        for i in range(B):
            lang_id = self.tokenizer.convert_tokens_to_ids(lang_codes[i])
            last_pos = token_lengths[i] - 1
            input_ids[i, last_pos] = lang_id
    
    @torch.no_grad()
    def forward(self, raw_text):
        """
        Args:
            raw_text: list[str] — may contain lang tags like "en_XX|||Hello"
        Returns:
            encoded: (B, Nt, 1024) — mBart encoder hidden states
            attention_mask: (B, Nt) — bool, True = valid token
        """
        device = next(self.encoder.parameters()).device
        
        # Parse language tags
        lang_codes = []
        clean_texts = []
        for t in raw_text:
            lang, text = parse_tagged_text(t)
            lang_codes.append(lang)
            clean_texts.append(text)
        
        # Tokenize
        enc = self.tokenizer(
            clean_texts,
            padding='longest',
            max_length=self.max_length,
            truncation=True,
            return_attention_mask=True,
            add_special_tokens=True,
            return_tensors="pt",
            return_length=True,
        )
        
        input_ids = enc.input_ids.to(device)
        attention_mask = enc.attention_mask.to(device)
        token_lengths = enc.length.to(device)
        
        # Correct language tokens
        self._correct_lang_tokens(input_ids, token_lengths, lang_codes)
        
        # Encode
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        encoded = outputs.last_hidden_state.detach()  # (B, Nt, 1024)
        
        return encoded, attention_mask.bool()


# =============================================================================
# Factory function — drop-in for LG-Tok's TextEmbedding dispatcher
# =============================================================================

def get_text_model(text_model_name: str, max_length: int = 128):
    """
    Returns the appropriate text model.
    For sign language: use 'mbart' or path to mbart checkpoint.
    Falls back to LG-Tok's original models for other names.
    """
    if text_model_name == 'mbart' or 'mbart' in text_model_name:
        path = text_model_name if os.path.isdir(text_model_name) else 'deps/mbart-h2s-csl-phoenix'
        return MBartTextWrapper(path, max_length)
    else:
        # Fallback to LG-Tok's original text models
        from models.tokenizer.text_wrapper import TextEmbedding
        return TextEmbedding(text_model_name, max_length)
