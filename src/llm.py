"""Open-weight LLM wrapper (vLLM AWQ or transformers 4-bit). Greedy decoding, thinking disabled."""
import re


def clean_answer(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = text.split("\n")[0].strip()
    text = re.sub(r"^(answer\s*:)\s*", "", text, flags=re.I).strip()
    return text.rstrip(".").strip()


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

    def generate(self, prompts, max_tokens=32, bs=8):
        texts = [self._render(p) for p in prompts]
        if self.backend == "vllm":
            from vllm import SamplingParams
            outs = self.llm.generate(texts, SamplingParams(temperature=0, max_tokens=max_tokens))
            return [clean_answer(o.outputs[0].text) for o in outs]
        import torch
        res = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], return_tensors="pt", padding=True).to(self.llm.device)
            with torch.no_grad():
                out = self.llm.generate(**enc, max_new_tokens=max_tokens, do_sample=False)
            for o in out:
                res.append(clean_answer(self.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)))
        return res
