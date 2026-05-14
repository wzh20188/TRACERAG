from __future__ import annotations

import json
import re
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


ANSWER_PATTERN = re.compile(r"\b(yes|no|maybe)\b", re.IGNORECASE)


@dataclass
class GenerationResult:
    answer: str
    rationale: str
    raw_text: str
    candidate_scores: dict[str, float] | None = None


def build_pubmedqa_prompt(question: str, evidence: list[dict], max_doc_chars: int) -> str:
    evidence_chunks = []
    for idx, item in enumerate(evidence, start=1):
        source_text = item.get("sentence") or item.get("text") or ""
        snippet = source_text[:max_doc_chars].strip().replace("\n", " ")
        evidence_chunks.append(f"[{idx}] {snippet}")
    joined_evidence = "\n".join(evidence_chunks)
    return (
        "You are a medical evidence judge for PubMedQA.\n"
        "Read the question and the evidence passages.\n"
        "Choose exactly one label: yes, no, or maybe.\n"
        "Use 'yes' when the evidence supports the question.\n"
        "Use 'no' when the evidence refutes the question.\n"
        "Use 'maybe' only when the evidence is mixed, inconclusive, or insufficient.\n"
        "If the evidence clearly supports or rejects the question, do not choose 'maybe'.\n\n"
        f"Question: {question}\n\n"
        f"Evidence:\n{joined_evidence}\n\n"
        "Label:"
    )


class HuggingFaceGenerator:
    def __init__(self, model_name: str, device: str = "cuda", temperature: float = 0.0):
        self.model_name = model_name
        self.device = device
        self.temperature = temperature
        model_path = str(model_name)
        local_files_only = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(__import__("pathlib"), "Path"):
            from pathlib import Path

            local_files_only = Path(model_path).exists()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_files_only)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model_kwargs = {"dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32}
        if device == "cuda" and torch.cuda.is_available():
            model_kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            **model_kwargs,
        )
        if device != "cuda" or not torch.cuda.is_available():
            self.model.to(device)
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int) -> GenerationResult:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            rendered = prompt
        inputs = self.tokenizer(rendered, return_tensors="pt")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "do_sample": self.temperature > 0.0,
        }
        if self.temperature > 0.0:
            generation_kwargs["temperature"] = self.temperature
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **generation_kwargs)
        completion_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        raw_text = self.tokenizer.decode(completion_tokens, skip_special_tokens=True).strip()
        answer = self._parse_answer(raw_text)
        rationale = self._parse_rationale(raw_text)
        return GenerationResult(answer=answer, rationale=rationale, raw_text=raw_text)

    def classify_choices(self, prompt: str, choices: list[str]) -> GenerationResult:
        rendered = self._render_prompt(prompt)
        prompt_ids = self.tokenizer(rendered, add_special_tokens=False)["input_ids"]
        if not prompt_ids:
            raise ValueError("Prompt tokenization produced an empty sequence.")

        sequence_texts = [rendered + f" {choice}" for choice in choices]
        batch = self.tokenizer(
            sequence_texts,
            padding=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        batch = {key: value.to(self.model.device) for key, value in batch.items()}

        with torch.no_grad():
            outputs = self.model(**batch)
        logits = outputs.logits
        candidate_scores: dict[str, float] = {}
        prompt_len = len(prompt_ids)

        for row_index, choice in enumerate(choices):
            full_len = int(batch["attention_mask"][row_index].sum().item())
            if full_len <= prompt_len:
                raise ValueError(f"Choice '{choice}' did not add any tokens.")
            candidate_targets = batch["input_ids"][row_index, prompt_len:full_len]
            candidate_logits = logits[row_index, prompt_len - 1 : full_len - 1, :]
            log_probs = candidate_logits.log_softmax(dim=-1)
            token_log_probs = log_probs.gather(-1, candidate_targets.unsqueeze(-1)).squeeze(-1)
            candidate_scores[choice] = float(token_log_probs.mean().item())

        best_choice = max(candidate_scores, key=candidate_scores.get)
        raw_text = json.dumps(
            {
                "mode": "choice_scoring",
                "selected": best_choice,
                "scores": candidate_scores,
            },
            ensure_ascii=False,
        )
        return GenerationResult(
            answer=best_choice,
            rationale="",
            raw_text=raw_text,
            candidate_scores=candidate_scores,
        )

    def _render_prompt(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    @staticmethod
    def _parse_answer(raw_text: str) -> str:
        match = ANSWER_PATTERN.search(raw_text)
        if not match:
            return "maybe"
        return match.group(1).lower()

    @staticmethod
    def _parse_rationale(raw_text: str) -> str:
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        for line in lines:
            if line.lower().startswith("rationale:"):
                return line.split(":", 1)[1].strip()
        return lines[1] if len(lines) > 1 else (lines[0] if lines else "")
