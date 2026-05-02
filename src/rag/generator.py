import time
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering


class QAGenerator:
    def __init__(self, model_name: str = "distilbert-base-cased-distilled-squad"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.eval()

    def generate(self, question: str, contexts: list[str]):
        context = " ".join(contexts)

        start = time.perf_counter()

        inputs = self.tokenizer(
            question,
            context,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = self.model(**inputs)

        start_idx = torch.argmax(outputs.start_logits)
        end_idx = torch.argmax(outputs.end_logits)

        if end_idx < start_idx:
            answer = ""
        else:
            answer_tokens = inputs["input_ids"][0][start_idx:end_idx + 1]
            answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)

        confidence = float(
            torch.max(torch.softmax(outputs.start_logits, dim=-1)) *
            torch.max(torch.softmax(outputs.end_logits, dim=-1))
        )

        end = time.perf_counter()

        return {
            "answer": answer,
            "score": confidence,
            "generation_latency_sec": end - start,
        }