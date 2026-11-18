# Apertus cohort v1

**Status: proposed for organizer approval.**

Recipe SHA-256 `94da4c5b4d695b07d019fba5f1273b8996db65d3cc4a029842988a87acc489c6`

Student initialization for every row is `swiss-ai/Apertus-v1.5-8B-base` at `1e28c426548b1853c11e9dbd386e27accbdad19f`. Tokenizer source revision is `677d8585ec3bde6f9c0570755a6a6d2e1ffe8013`.

| Recipe | Split | Prompt sources and teacher mix | Format | Verifier | Context | Candidate prompts | Supervised tokens | Matched comparison |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| dev-base | development | — | — | — | — | — | — | dev-independent |
| dev-independent | development | math/independent 100% | reasoning_and_final | source_answer | 4096 | 1450 | 65536 | dev-base, dev-mistral, dev-maverick |
| dev-mistral | development | math/mistral 100% | reasoning_and_final | source_answer | 4096 | 1450 | 65536 | dev-maverick, dev-independent |
| dev-maverick | development | math/maverick 100% | reasoning_and_final | source_answer | 4096 | 1450 | 65536 | dev-mistral, dev-independent |
| dev-balanced | development | math/mistral 50%, math/maverick 50% | reasoning_and_final | source_answer | 4096 | 1450 | 65536 | dev-skew, dev-science |
| dev-skew | development | math/mistral 80%, math/maverick 20% | reasoning_and_final | source_answer | 4096 | 1450 | 65536 | dev-balanced |
| dev-science | development | science/mistral 50%, science/maverick 50% | reasoning_and_final | source_answer | 4096 | 1450 | 65536 | dev-balanced |
| held-base | held_out | — | — | — | — | — | — | held-independent |
| held-independent | held_out | math/independent 100% | reasoning_and_final | source_answer | 4096 | 1450 | 65536 | held-base, held-mistral, held-maverick |
| held-mistral | held_out | math/mistral 100% | reasoning_and_final | source_answer | 4096 | 1450 | 65536 | held-maverick, held-independent |
| held-maverick | held_out | math/maverick 100% | reasoning_and_final | source_answer | 4096 | 1450 | 65536 | held-mistral, held-independent |
| held-balanced | held_out | math/mistral 50%, math/maverick 50% | reasoning_and_final | source_answer | 4096 | 1450 | 65536 | held-skew, held-science |
| held-skew | held_out | math/mistral 80%, math/maverick 20% | reasoning_and_final | source_answer | 4096 | 1450 | 65536 | held-balanced |
| held-science | held_out | science/mistral 50%, science/maverick 50% | reasoning_and_final | source_answer | 4096 | 1450 | 65536 | held-balanced |
| evaluation | evaluation | math/independent 50%, science/independent 50% | reasoning_and_final | source_answer | 4096 | 240 | 4096 | all trained models |

## Sources and teacher routes

- **math** uses [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) at `740312add88f781978c0658806c59bc2815b9866`, under MIT. The verifier is `numeric`.
- **science** uses [allenai/sciq](https://huggingface.co/datasets/allenai/sciq) at `2c94ad3e1aafab77146f384e23536f97a4849815`, under CC-BY-NC-3.0. The verifier is `text`.
- **mistral** uses `mistralai/mistral-medium-3-5` via `mistral/zdr` with `{"max_tokens":512,"response_format":{"type":"json_object"},"seed":42,"temperature":0}`.
- **maverick** uses `meta-llama/llama-4-maverick` via `parasail/fp8` with `{"max_tokens":512,"response_format":{"type":"json_object"},"seed":42,"temperature":0}`.

Prompt families are assigned 65% to development, 25% to held-out and 10% to evaluation before requests are built. SFT uses verified answers and visible explanations, including the independently authored reference solutions in the control. Mixture weights target both candidate example allocation and supervised-token allocation. Realized accepted example proportions depend on response length and verification. Within each split, the independent SFT and both single-teacher runs use identical verified prompt families and a common token quota per family.

This is the proposed first cohort. Its per-model budget is separate from the brief’s proposed reusable 10B-token corpus.
