import gc
import json
import os
import re
import torch
import logging
from itertools import cycle
from ncodec.codec import TTSCodec
from lmdeploy import pipeline, GenerationConfig, TurbomindEngineConfig

try:
    from lmdeploy import PytorchEngineConfig
except ImportError:  # pragma: no cover - depends on lmdeploy version
    PytorchEngineConfig = None

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:  # pragma: no cover - depends on environment
    AutoModelForCausalLM = None
    AutoTokenizer = None

from mira.utils import clear_cache, split_text

logger = logging.getLogger(__name__)

# Minimum number of speech tokens required for the ONNX decoder's Conv layer
# to produce a valid output. Below this threshold, the model produces empty
# tensors that crash at the /out_project/Conv node.
MIN_SPEECH_TOKENS = 10
REQUIRED_MODEL_FILES = (
    "added_tokens.json",
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def has_required_token(token_map: dict, token_name: str) -> bool:
    """Accept both plain and wrapped HF token spellings."""
    return token_name in token_map or f"<|{token_name}|>" in token_map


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

    def __init__(
        self,
        model_dir="YatharthS/MiraTTS",
        tp=1,
        enable_prefix_caching=True,
        cache_max_entry_count=0.2,
        backend: str = "auto",
    ):
        self._validate_model_snapshot(model_dir)
        self._ensure_tokenizer_config(model_dir)
        self.model_dir = model_dir
        self.tp = tp
        self.enable_prefix_caching = enable_prefix_caching
        self.cache_max_entry_count = cache_max_entry_count
        self._hf_model = None
        self._hf_tokenizer = None
        self.backend = self._resolve_backend(backend)
        self.pipe = self._build_pipeline(self.backend)
        self.set_params()
        self.codec = TTSCodec()

    def _resolve_backend(self, backend: str) -> str:
        """Pick an inference backend, preferring Transformers on Colab/T4 GPUs."""
        backend = os.getenv("VIRA_TTS_BACKEND", backend).strip().lower()
        if backend in {"turbomind", "pytorch", "transformers"}:
            return backend

        if backend not in {"", "auto"}:
            logger.warning("Unknown backend %r. Falling back to automatic selection.", backend)

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0).upper()
            major, _minor = torch.cuda.get_device_capability(0)
            if AutoModelForCausalLM is not None and AutoTokenizer is not None and ("T4" in gpu_name or major < 8):
                logger.info("Selecting Transformers backend for GPU %s", gpu_name)
                return "transformers"
            if PytorchEngineConfig is not None and ("T4" in gpu_name or major < 8):
                logger.info("Selecting PyTorch backend for GPU %s", gpu_name)
                return "pytorch"

        return "turbomind"

    def _build_pipeline(self, backend: str):
        """Construct the requested inference backend."""
        self._hf_model = None
        self._hf_tokenizer = None

        if backend == "transformers":
            if AutoModelForCausalLM is None or AutoTokenizer is None:
                raise RuntimeError(
                    "Transformers backend is unavailable in this environment. "
                    "Install transformers>=4.57.6 or use VIRA_TTS_BACKEND=turbomind."
                )

            logger.info("Loading Transformers backend")
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_dir,
                trust_remote_code=True,
            )
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id

            model_kwargs = {
                "trust_remote_code": True,
                "low_cpu_mem_usage": True,
            }
            if torch.cuda.is_available():
                model_kwargs["torch_dtype"] = torch.float16
                model_kwargs["device_map"] = "auto"

            model = AutoModelForCausalLM.from_pretrained(
                self.model_dir,
                **model_kwargs,
            )
            model.eval()
            self._hf_tokenizer = tokenizer
            self._hf_model = model
            return model

        if backend == "pytorch":
            if PytorchEngineConfig is None:
                raise RuntimeError(
                    "LMDeploy PyTorch backend is unavailable in this environment. "
                    "Install a version that exposes PytorchEngineConfig or use VIRA_TTS_BACKEND=transformers."
                )

            logger.info("Loading LMDeploy pipeline with PyTorch backend")
            backend_config = PytorchEngineConfig(tp=self.tp)
            return pipeline(self.model_dir, backend_config=backend_config)

        logger.info("Loading LMDeploy pipeline with TurboMind backend")
        backend_config = TurbomindEngineConfig(
            cache_max_entry_count=self.cache_max_entry_count,
            tp=self.tp,
            dtype='bfloat16',
            enable_prefix_caching=self.enable_prefix_caching,
        )
        return pipeline(self.model_dir, backend_config=backend_config)

    def _switch_backend(self, backend: str) -> bool:
        """Rebuild the pipeline on a different backend when generation is degenerate."""
        if backend == self.backend:
            return False

        try:
            self.pipe = self._build_pipeline(backend)
        except Exception as error:
            logger.warning("Failed to switch backend from %s to %s: %s", self.backend, backend, error)
            return False

        logger.warning("Switched LMDeploy backend from %s to %s", self.backend, backend)
        self.backend = backend
        return True

    def _fallback_backends(self) -> list[str]:
        """Return fallback backends ordered by preference for the current backend."""
        fallbacks: list[str] = []
        if self.backend == "turbomind":
            if PytorchEngineConfig is not None:
                fallbacks.append("pytorch")
            if AutoModelForCausalLM is not None and AutoTokenizer is not None:
                fallbacks.append("transformers")
        elif self.backend == "pytorch":
            if AutoModelForCausalLM is not None and AutoTokenizer is not None:
                fallbacks.append("transformers")
        return fallbacks

    @staticmethod
    def _validate_model_snapshot(model_dir: str) -> None:
        """
        Validate local HF snapshots before LMDeploy loads them.

        This model depends on custom speech/context tokens. If the snapshot is
        partial or `added_tokens.json` is wrong, the LLM often degenerates into
        punctuation-only output such as "!!!!!!!!".
        """
        if not os.path.isdir(model_dir):
            return

        missing_files = [
            filename for filename in REQUIRED_MODEL_FILES
            if not os.path.isfile(os.path.join(model_dir, filename))
        ]
        if missing_files:
            missing = ", ".join(missing_files)
            raise RuntimeError(
                f"Model snapshot at {model_dir!r} is incomplete. Missing files: {missing}. "
                "Delete the local snapshot and download it again from Hugging Face."
            )

        added_tokens_path = os.path.join(model_dir, "added_tokens.json")
        try:
            with open(added_tokens_path, "r", encoding="utf-8") as f:
                added_tokens = json.load(f)
        except Exception as error:
            raise RuntimeError(
                f"Failed to read {added_tokens_path}. The model snapshot may be corrupted. "
                "Delete the local snapshot and download it again."
            ) from error

        required_tokens = ("speech_token_0", "speech_token_1", "context_token_0", "context_token_1")
        missing_tokens = [token for token in required_tokens if not has_required_token(added_tokens, token)]
        if missing_tokens:
            missing = ", ".join(missing_tokens)
            raise RuntimeError(
                f"Tokenizer snapshot at {model_dir!r} is missing required custom tokens: {missing}. "
                "This usually causes punctuation-only generations. Delete the local snapshot and re-download it."
            )

    @staticmethod
    def _ensure_tokenizer_config(model_dir: str) -> None:
        """
        Patch local HF tokenizer configs that need the regex compatibility fix.

        Some recent tokenizers emit a warning and tokenize incorrectly unless
        `fix_mistral_regex=True` is present in tokenizer_config.json. In this
        project that can corrupt `context_token_*` / `speech_token_*` handling
        badly enough for the model to emit punctuation instead of audio tokens.
        """
        if not os.path.isdir(model_dir):
            return

        tokenizer_config_path = os.path.join(model_dir, "tokenizer_config.json")
        if not os.path.isfile(tokenizer_config_path):
            return

        try:
            with open(tokenizer_config_path, "r", encoding="utf-8") as f:
                tokenizer_config = json.load(f)
        except Exception as error:
            logger.warning("Failed to read tokenizer config at %s: %s", tokenizer_config_path, error)
            return

        if tokenizer_config.get("fix_mistral_regex") is True:
            return

        tokenizer_config["fix_mistral_regex"] = True
        try:
            with open(tokenizer_config_path, "w", encoding="utf-8") as f:
                json.dump(tokenizer_config, f, ensure_ascii=False, indent=2)
                f.write("\n")
            logger.info("Patched tokenizer config with fix_mistral_regex=True: %s", tokenizer_config_path)
        except Exception as error:
            logger.warning("Failed to patch tokenizer config at %s: %s", tokenizer_config_path, error)

    def set_params(self, top_p=0.95, top_k=50, temperature=0.8, max_new_tokens=1024, repetition_penalty=1.2, min_p=0.05):
        """Set sampling parameters for all generation backends."""
        self.sampling_params = {
            "top_p": top_p,
            "top_k": top_k,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": repetition_penalty,
            "min_p": min_p,
            "do_sample": True,
        }
        self.gen_config = GenerationConfig(**self.sampling_params)
      
    def c_cache(self):
        clear_cache()

    def split_text(self, text):
        return split_text(text)

    @staticmethod
    def _extract_speech_token_ids(text: str) -> list[str]:
        """Extract speech token ids exactly the way the codec decoder does."""
        return re.findall(r"speech_token_(\d+)", text)

    @classmethod
    def _sanitize_speech_tokens(cls, text: str) -> tuple[str, int]:
        """
        Keep only decoder-compatible speech tokens from LLM output.

        This mirrors the codec decoder's regex parsing and strips any extra
        assistant text before the tokens reach ONNX.
        """
        token_ids = cls._extract_speech_token_ids(text)
        token_text = " ".join(f"speech_token_{token_id}" for token_id in token_ids)
        return token_text, len(token_ids)

    @classmethod
    def _count_speech_tokens(cls, text: str) -> int:
        """Count speech tokens exactly the way the codec decoder does."""
        return len(cls._extract_speech_token_ids(text))

    @staticmethod
    def _count_context_tokens(text: str) -> int:
        """Count context_token_XXX patterns in encoded reference audio."""
        return len(re.findall(r"context_token_\d+", text))

    @staticmethod
    def _is_empty_decoder_shape_error(error: Exception) -> bool:
        """Detect the known ONNX failure caused by too-short speech token input."""
        message = str(error)
        return "/out_project/Conv" in message or "Invalid input shape: {0}" in message

    @staticmethod
    def _preview_response(text: str, limit: int = 200) -> str:
        """Compact response preview for logs and exceptions."""
        return text[:limit].replace("\n", "\\n")

    def _generate_response_text(self, formatted_prompt: str) -> str:
        """Generate raw text from the currently selected backend."""
        if self.backend == "transformers":
            if self._hf_model is None or self._hf_tokenizer is None:
                raise RuntimeError("Transformers backend is not initialized.")

            inputs = self._hf_tokenizer(
                formatted_prompt,
                return_tensors="pt",
                add_special_tokens=False,
            )

            model_device = next(self._hf_model.parameters()).device
            inputs = {name: tensor.to(model_device) for name, tensor in inputs.items()}

            generation_kwargs = {
                "do_sample": self.sampling_params["do_sample"],
                "top_p": self.sampling_params["top_p"],
                "top_k": self.sampling_params["top_k"],
                "temperature": self.sampling_params["temperature"],
                "max_new_tokens": self.sampling_params["max_new_tokens"],
                "repetition_penalty": self.sampling_params["repetition_penalty"],
                "pad_token_id": self._hf_tokenizer.pad_token_id,
                "eos_token_id": self._hf_tokenizer.eos_token_id,
                "use_cache": True,
            }
            if self.sampling_params["min_p"] is not None:
                generation_kwargs["min_p"] = self.sampling_params["min_p"]

            with torch.inference_mode():
                output = self._hf_model.generate(**inputs, **generation_kwargs)

            prompt_len = inputs["input_ids"].shape[-1]
            generated_ids = output[0][prompt_len:]
            return self._hf_tokenizer.decode(
                generated_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )

        response = self.pipe([formatted_prompt], gen_config=self.gen_config, do_preprocess=False)
        return response[0].text

    def _decode_with_retries(
        self,
        formatted_prompt: str,
        context_tokens: str,
        max_retries: int = 3,
        log_prefix: str = "",
        allow_backend_fallback: bool = True,
    ) -> torch.Tensor:
        """
        Generate speech tokens and decode them, retrying when the LLM emits
        too few tokens or the ONNX decoder still rejects the sequence.
        """
        required_speech_tokens = MIN_SPEECH_TOKENS
        last_error = None
        last_resp_text = ""
        last_n_tokens = 0

        prefix = f"{log_prefix}: " if log_prefix else ""

        for attempt in range(max_retries):
            resp_text = self._generate_response_text(formatted_prompt)
            speech_token_text, n_tokens = self._sanitize_speech_tokens(resp_text)

            last_resp_text = resp_text
            last_n_tokens = n_tokens

            if n_tokens < required_speech_tokens:
                if n_tokens == 0:
                    logger.warning(
                        "%sAttempt %d/%d: LLM produced 0 speech tokens, retrying...",
                        prefix, attempt + 1, max_retries,
                    )
                else:
                    logger.warning(
                        "%sAttempt %d/%d: LLM produced only %d speech tokens "
                        "(minimum %d required before decode), retrying...",
                        prefix, attempt + 1, max_retries, n_tokens, required_speech_tokens,
                    )
                continue

            try:
                return self.codec.decode(speech_token_text, context_tokens)
            except Exception as error:
                last_error = error

                if self._is_empty_decoder_shape_error(error):
                    required_speech_tokens = max(required_speech_tokens + 1, n_tokens + 1)
                    logger.warning(
                        "%sAttempt %d/%d: Decoder rejected %d speech tokens with an "
                        "empty-shape Conv error. Raising the minimum to %d and retrying...",
                        prefix, attempt + 1, max_retries, n_tokens, required_speech_tokens,
                    )
                else:
                    logger.warning(
                        "%sAttempt %d/%d: Decoder failed with %d speech tokens, retrying... Error: %s",
                        prefix, attempt + 1, max_retries, n_tokens, error,
                    )

        error_message = (
            f"{prefix}LLM failed to generate a decodable speech token sequence after {max_retries} attempts. "
            f"Got {last_n_tokens} tokens on the final attempt (minimum {required_speech_tokens} required). "
            f"Last response ({len(last_resp_text)} chars): {self._preview_response(last_resp_text)!r}"
        )

        if allow_backend_fallback and last_n_tokens == 0:
            for fallback_backend in self._fallback_backends():
                previous_backend = self.backend
                if not self._switch_backend(fallback_backend):
                    continue

                logger.warning(
                    "%s%s generated no speech tokens. Retrying once with the %s backend.",
                    prefix,
                    previous_backend,
                    fallback_backend,
                )
                return self._decode_with_retries(
                    formatted_prompt,
                    context_tokens,
                    max_retries=max_retries,
                    log_prefix=log_prefix,
                    allow_backend_fallback=False,
                )

        if last_error is not None:
            error_message += f" Last decoder error: {last_error}"
            raise RuntimeError(error_message) from last_error
        raise RuntimeError(error_message)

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
        if self._count_context_tokens(context_tokens) == 0:
            raise ValueError(
                "Reference audio encoding produced 0 context tokens. "
                "Please use a valid speech reference sample."
            )

        formatted_prompt = self.codec.format_prompt(text, context_tokens, None)
        audio = self._decode_with_retries(formatted_prompt, context_tokens, max_retries=max_retries)

        # Apply fade in/out
        sample_rate = 48000
        fade_in_samples = int(fade_in_ms * sample_rate / 1000)
        fade_out_samples = int(fade_out_ms * sample_rate / 1000)
        audio = apply_fade_in_out(audio, fade_in_samples, fade_out_samples)

        return audio

    def batch_generate(
        self,
        prompts,
        context_tokens,
        crossfade_ms: int = 50,
        fade_in_ms: int = 10,
        fade_out_ms: int = 50,
        max_retries: int = 3,
    ):
        """
        Generates speech from text, for larger batch size with crossfade.

        Args:
            prompts (list): Input for tts model, list of prompts
            context_tokens (list): List of context tokens
            crossfade_ms: Crossfade duration between sentences in milliseconds
            fade_in_ms: Fade in duration at the beginning in milliseconds
            fade_out_ms: Fade out duration at the end in milliseconds
            max_retries: Max single-sentence retry attempts for invalid batch outputs
        """
        formatted_prompts = []
        for prompt, context_token in zip(prompts, cycle(context_tokens)):
            if self._count_context_tokens(context_token) == 0:
                raise ValueError(
                    "Reference audio encoding produced 0 context tokens. "
                    "Please use a valid speech reference sample."
                )
            formatted_prompt = self.codec.format_prompt(prompt, context_token, None)
            formatted_prompts.append(formatted_prompt)

        responses = self.pipe(formatted_prompts, gen_config=self.gen_config, do_preprocess=False)
        generated_tokens = [response.text for response in responses]

        audios = []
        for i, (formatted_prompt, generated_token, context_token) in enumerate(
            zip(formatted_prompts, generated_tokens, cycle(context_tokens))
        ):
            speech_token_text, n_tokens = self._sanitize_speech_tokens(generated_token)

            try:
                if n_tokens < MIN_SPEECH_TOKENS:
                    raise RuntimeError(
                        f"Batch output contained only {n_tokens} speech tokens. "
                        "Falling back to single-sentence retry."
                    )

                audio = self.codec.decode(speech_token_text, context_token)
            except Exception as error:
                logger.warning(
                    "Sentence %d: Batch decode failed with %d speech tokens, retrying individually. Error: %s",
                    i + 1, n_tokens, error,
                )
                try:
                    audio = self._decode_with_retries(
                        formatted_prompt,
                        context_token,
                        max_retries=max_retries,
                        log_prefix=f"Sentence {i + 1}",
                    )
                except Exception as retry_error:
                    logger.error("Sentence %d: %s", i + 1, retry_error)
                    continue

            audios.append(audio)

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
            

