import gc
import re
import torch
import logging
from itertools import cycle
from ncodec.codec import TTSCodec
from lmdeploy import pipeline, GenerationConfig, TurbomindEngineConfig

from mira.utils import clear_cache, split_text

logger = logging.getLogger(__name__)

# Minimum number of speech tokens required for the ONNX decoder's Conv layer
# to produce a valid output. Below this threshold, the model produces empty
# tensors that crash at the /out_project/Conv node.
MIN_SPEECH_TOKENS = 10


def crossfade_audio(audio1: torch.Tensor, audio2: torch.Tensor, crossfade_samples: int) -> torch.Tensor:
    """
    Crossfade between two audio tensors.

    Args:
        audio1: First audio tensor (1D)
        audio2: Second audio tensor (1D)
        crossfade_samples: Number of samples for crossfade

    Returns:
        Concatenated audio with crossfade applied
    """
    if crossfade_samples <= 0 or len(audio1) < crossfade_samples or len(audio2) < crossfade_samples:
        return torch.cat([audio1, audio2], dim=0)

    # Create fade curves
    fade_out = torch.linspace(1.0, 0.0, crossfade_samples, device=audio1.device, dtype=audio1.dtype)
    fade_in = torch.linspace(0.0, 1.0, crossfade_samples, device=audio2.device, dtype=audio2.dtype)

    # Apply crossfade
    audio1_end = audio1[-crossfade_samples:] * fade_out
    audio2_start = audio2[:crossfade_samples] * fade_in
    crossfaded = audio1_end + audio2_start

    # Concatenate: audio1[:-crossfade] + crossfaded + audio2[crossfade:]
    result = torch.cat([
        audio1[:-crossfade_samples],
        crossfaded,
        audio2[crossfade_samples:]
    ], dim=0)

    return result


def apply_fade_in_out(audio: torch.Tensor, fade_in_samples: int = 0, fade_out_samples: int = 0) -> torch.Tensor:
    """
    Apply fade in and fade out to audio.

    Args:
        audio: Audio tensor (1D)
        fade_in_samples: Number of samples for fade in
        fade_out_samples: Number of samples for fade out

    Returns:
        Audio with fades applied
    """
    audio = audio.clone()

    if fade_in_samples > 0 and len(audio) > fade_in_samples:
        fade_in = torch.linspace(0.0, 1.0, fade_in_samples, device=audio.device, dtype=audio.dtype)
        audio[:fade_in_samples] = audio[:fade_in_samples] * fade_in

    if fade_out_samples > 0 and len(audio) > fade_out_samples:
        fade_out = torch.linspace(1.0, 0.0, fade_out_samples, device=audio.device, dtype=audio.dtype)
        audio[-fade_out_samples:] = audio[-fade_out_samples:] * fade_out

    return audio

class MiraTTS:

    def __init__(self, model_dir="YatharthS/MiraTTS", tp=1, enable_prefix_caching=True, cache_max_entry_count=0.2):
        
        backend_config = TurbomindEngineConfig(cache_max_entry_count=cache_max_entry_count, tp=tp, dtype='bfloat16', enable_prefix_caching=enable_prefix_caching)
        self.pipe = pipeline(model_dir, backend_config=backend_config)
        self.gen_config = GenerationConfig(top_p=0.95,
                              top_k=50,
                              temperature=0.8,
                              max_new_tokens=1024,
                              repetition_penalty=1.2,
                              do_sample=True,
                              min_p=0.05)
        self.codec = TTSCodec()

    def set_params(self, top_p=0.95, top_k=50, temperature=0.8, max_new_tokens=1024, repetition_penalty=1.2, min_p=0.05):
        """sets sampling parameters for the llm"""
      
        self.gen_config = GenerationConfig(top_p=top_p, top_k=top_k, temperature=temperature, max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty, min_p=min_p, do_sample=True)
      
    def c_cache(self):
        clear_cache()

    def split_text(self, text):
        return split_text(text)

    @staticmethod
    def _count_speech_tokens(text: str) -> int:
        """Count speech_token_XXX patterns in LLM output."""
        return len(re.findall(r"speech_token_\d+", text))

    def encode_audio(self, audio_file):
        """encodes audio into context tokens"""
      
        context_tokens = self.codec.encode(audio_file)
        return context_tokens

        
    def generate(self, text, context_tokens, fade_in_ms: int = 10, fade_out_ms: int = 50, max_retries: int = 3):
        """
        Generates speech from input text.

        Args:
            text: Input text
            context_tokens: Context tokens from reference audio
            fade_in_ms: Fade in duration in milliseconds
            fade_out_ms: Fade out duration in milliseconds
            max_retries: Max attempts if LLM produces no/insufficient speech tokens
        """
        formatted_prompt = self.codec.format_prompt(text, context_tokens, None)

        for attempt in range(max_retries):
            response = self.pipe([formatted_prompt], gen_config=self.gen_config, do_preprocess=False)
            resp_text = response[0].text
            n_tokens = self._count_speech_tokens(resp_text)

            if n_tokens >= MIN_SPEECH_TOKENS:
                break

            if n_tokens == 0:
                logger.warning(
                    "Attempt %d/%d: LLM produced 0 speech tokens, retrying...",
                    attempt + 1, max_retries,
                )
            else:
                logger.warning(
                    "Attempt %d/%d: LLM produced only %d speech tokens "
                    "(minimum %d required for ONNX decoder), retrying...",
                    attempt + 1, max_retries, n_tokens, MIN_SPEECH_TOKENS,
                )
        else:
            raise RuntimeError(
                f"LLM failed to generate enough speech tokens after {max_retries} attempts. "
                f"Got {n_tokens} tokens (minimum {MIN_SPEECH_TOKENS}). "
                f"Last response ({len(resp_text)} chars): {resp_text[:200]!r}"
            )

        try:
            audio = self.codec.decode(resp_text, context_tokens)
        except Exception as e:
            raise RuntimeError(
                f"ONNX decoder failed (got {n_tokens} speech tokens). "
                f"This usually means the LLM output was malformed. "
                f"Original error: {e}"
            ) from e

        # Apply fade in/out
        sample_rate = 48000
        fade_in_samples = int(fade_in_ms * sample_rate / 1000)
        fade_out_samples = int(fade_out_ms * sample_rate / 1000)
        audio = apply_fade_in_out(audio, fade_in_samples, fade_out_samples)

        return audio

    def batch_generate(self, prompts, context_tokens, crossfade_ms: int = 50, fade_in_ms: int = 10, fade_out_ms: int = 50):
        """
        Generates speech from text, for larger batch size with crossfade.

        Args:
            prompts (list): Input for tts model, list of prompts
            context_tokens (list): List of context tokens
            crossfade_ms: Crossfade duration between sentences in milliseconds
            fade_in_ms: Fade in duration at the beginning in milliseconds
            fade_out_ms: Fade out duration at the end in milliseconds
        """
        formatted_prompts = []
        for prompt, context_token in zip(prompts, cycle(context_tokens)):
            formatted_prompt = self.codec.format_prompt(prompt, context_token, None)
            formatted_prompts.append(formatted_prompt)

        responses = self.pipe(formatted_prompts, gen_config=self.gen_config, do_preprocess=False)
        generated_tokens = [response.text for response in responses]

        audios = []
        for i, (generated_token, context_token) in enumerate(zip(generated_tokens, cycle(context_tokens))):
            n_tokens = self._count_speech_tokens(generated_token)
            if n_tokens < MIN_SPEECH_TOKENS:
                if n_tokens == 0:
                    logger.warning(
                        "Sentence %d produced 0 speech tokens, skipping. "
                        "Response: %r", i + 1, generated_token[:100],
                    )
                else:
                    logger.warning(
                        "Sentence %d produced only %d speech tokens "
                        "(minimum %d for ONNX decoder), skipping. "
                        "Response: %r",
                        i + 1, n_tokens, MIN_SPEECH_TOKENS, generated_token[:100],
                    )
                continue
            try:
                audio = self.codec.decode(generated_token, context_token)
                audios.append(audio)
            except Exception as e:
                logger.error(
                    "Sentence %d: ONNX decoder failed with %d speech tokens: %s",
                    i + 1, n_tokens, e,
                )
                continue

        if not audios:
            raise RuntimeError(
                "LLM failed to generate speech tokens for any sentence. "
                "Please try again or check model/input."  
            )

        # Apply crossfade between audio segments
        sample_rate = 48000
        crossfade_samples = int(crossfade_ms * sample_rate / 1000)

        if len(audios) == 1:
            combined_audio = audios[0]
        else:
            # Start with first audio
            combined_audio = audios[0]
            # Crossfade each subsequent audio
            for audio in audios[1:]:
                combined_audio = crossfade_audio(combined_audio, audio, crossfade_samples)

        # Apply fade in at the beginning and fade out at the end
        fade_in_samples = int(fade_in_ms * sample_rate / 1000)
        fade_out_samples = int(fade_out_ms * sample_rate / 1000)
        combined_audio = apply_fade_in_out(combined_audio, fade_in_samples, fade_out_samples)

        return combined_audio
            

