"""LLM wrapper and robust parser for attributed QA and abstention."""
import re

ABSTAIN_PATTERNS = [
    r"\babstain\b",
    r"\bcannot answer\b",
    r"\binsufficient\b",
    r"\bnot enough information\b",
    r"\bunknown\b",
    r"\bi don'?t know\b",
    r"\bno answer\b",
]


def parse_attributed_response(text, valid_context_ids=None):
    """
    Parses LLM output into answer, cited doc_ids, and abstained flag.
    Strips <think> tags and handles unstructured outputs robustly.
    """
    if valid_context_ids is None:
        valid_context_ids = set()
    else:
        valid_context_ids = set(valid_context_ids)

    # 1. Remove thinking traces
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

    # 2. Check for explicit abstention
    for pat in ABSTAIN_PATTERNS:
        if re.search(pat, cleaned, re.I):
            # Check if it's stating abstention
            # e.g., "Answer: ABSTAIN" or "ABSTAIN"
            if re.search(r"^(answer\s*:\s*)?abstain", cleaned, re.I) or "abstain" in cleaned.lower():
                return {"answer": "", "cited": [], "abstained": True}

    # 3. Extract citations line if present
    cite_matches = re.findall(r"p\d{5}", cleaned)
    # Check lines specifically for citations
    cited_ids = []
    seen = set()
    for d in cite_matches:
        if d in valid_context_ids and d not in seen:
            seen.add(d)
            cited_ids.append(d)

    # 4. Extract answer text
    # Remove citations line if present
    lines = [line.strip() for line in cleaned.split("\n") if line.strip()]
    answer_text = ""
    for line in lines:
        if re.match(r"^citations?\s*:", line, re.I):
            continue
        # If line starts with "Answer:", strip it
        m = re.match(r"^(?:answer\s*:)\s*(.*)", line, re.I)
        if m:
            answer_text = m.group(1).strip()
            break
        elif not answer_text:
            answer_text = line

    # Cleanup answer
    answer_text = answer_text.rstrip(".").strip()

    # If answer indicates abstention or is empty
    if not answer_text or any(re.search(pat, answer_text, re.I) for pat in ABSTAIN_PATTERNS):
        return {"answer": "", "cited": [], "abstained": True}

    return {"answer": answer_text, "cited": cited_ids, "abstained": False}


class LLM:
    def __init__(self, name, backend="vllm", max_model_len=8192, quantization="awq", tp=1):
        from transformers import AutoTokenizer
        self.name, self.backend = name, backend
        self.tok = AutoTokenizer.from_pretrained(name)
        if backend == "vllm":
            from vllm import LLM as V
            self.llm = V(model=name, quantization=quantization, dtype="half",
                         max_model_len=max_model_len, gpu_memory_utilization=0.90,
                         tensor_parallel_size=tp)
        else:
            import torch
            from transformers import AutoModelForCausalLM, BitsAndBytesConfig
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            self.llm = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map="auto")
            self.tok.padding_side = "left"

    def count_tokens(self, text):
        return len(self.tok.encode(text, add_special_tokens=False))

    def _render(self, prompt):
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def generate(self, prompts, max_tokens=64, bs=8):
        texts = [self._render(p) for p in prompts]
        if self.backend == "vllm":
            from vllm import SamplingParams
            outs = self.llm.generate(texts, SamplingParams(temperature=0, max_tokens=max_tokens))
            return [o.outputs[0].text for o in outs]
        import torch
        res = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], return_tensors="pt", padding=True).to(self.llm.device)
            with torch.no_grad():
                out = self.llm.generate(**enc, max_new_tokens=max_tokens, do_sample=False)
            for o in out:
                res.append(self.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True))
        return res
