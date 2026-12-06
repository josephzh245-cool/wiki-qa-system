"""
Fine-tuning a PyTorch model for Question Answering
Shows how to fine-tune locally using SQuAD-style data
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, get_linear_schedule_with_warmup
import json
from tqdm import tqdm
from typing import List, Dict


class SQuADDataset(Dataset):
    """Dataset for SQuAD-style question answering"""

    def __init__(self, contexts: List[str], questions: List[str],
                 answers: List[Dict], tokenizer, max_length: int = 384):
        self.contexts = contexts
        self.questions = questions
        self.answers = answers
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        context = self.contexts[idx]
        question = self.questions[idx]
        answer = self.answers[idx]

        # Tokenize context and question
        encoding = self.tokenizer(
            question,
            context,
            max_length=self.max_length,
            truncation=True,
            return_offsets_mapping=True,
            padding="max_length",
            return_tensors="pt"
        )

        # Find answer position in tokens
        answer_start = answer["start"]
        answer_text = answer["text"]

        # Map character positions to token positions
        offsets = encoding["offset_mapping"][0].numpy()
        answer_start_token = None
        answer_end_token = None

        for i, (start, end) in enumerate(offsets):
            if start == answer_start:
                answer_start_token = i
            if end == answer_start + len(answer_text):
                answer_end_token = i

        # Default if not found
        if answer_start_token is None:
            answer_start_token = 0
        if answer_end_token is None:
            answer_end_token = 0

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "start_positions": torch.tensor(answer_start_token),
            "end_positions": torch.tensor(answer_end_token),
        }


class QAFineTuner:
    """Fine-tune a QA model locally"""

    def __init__(self, model_name: str = "distilbert-base-uncased",
                 learning_rate: float = 3e-5, epochs: int = 3):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name).to(self.device)

        self.learning_rate = learning_rate
        self.epochs = epochs

        print(f"Using device: {self.device}")
        print(f"Model: {model_name}")

    def prepare_data(self, contexts: List[str], questions: List[str],
                     answers: List[Dict], batch_size: int = 16, train_split: float = 0.8):
        """Prepare training and validation data"""

        # Split data
        split_idx = int(len(contexts) * train_split)

        train_dataset = SQuADDataset(
            contexts[:split_idx],
            questions[:split_idx],
            answers[:split_idx],
            self.tokenizer
        )

        val_dataset = SQuADDataset(
            contexts[split_idx:],
            questions[split_idx:],
            answers[split_idx:],
            self.tokenizer
        )

        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.val_loader = DataLoader(val_dataset, batch_size=batch_size)

        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")

    def train(self):
        """Fine-tune the model"""

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        total_steps = len(self.train_loader) * self.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=total_steps
        )

        self.model.train()

        for epoch in range(self.epochs):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch+1}/{self.epochs}")
            print(f"{'='*50}")

            total_loss = 0
            progress_bar = tqdm(self.train_loader, desc="Training")

            for batch in progress_bar:
                optimizer.zero_grad()

                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                start_positions = batch["start_positions"].to(self.device)
                end_positions = batch["end_positions"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    start_positions=start_positions,
                    end_positions=end_positions
                )

                loss = outputs.loss
                total_loss += loss.item()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                optimizer.step()
                scheduler.step()

                progress_bar.set_postfix({"loss": loss.item()})

            avg_loss = total_loss / len(self.train_loader)
            print(f"Average training loss: {avg_loss:.4f}")

            # Validation
            self.evaluate()

    def evaluate(self):
        """Evaluate on validation set"""
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                start_positions = batch["start_positions"].to(self.device)
                end_positions = batch["end_positions"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    start_positions=start_positions,
                    end_positions=end_positions
                )

                total_loss += outputs.loss.item()

        avg_loss = total_loss / len(self.val_loader)
        print(f"Validation loss: {avg_loss:.4f}")
        self.model.train()

    def save_model(self, path: str):
        """Save the fine-tuned model"""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"Model saved to {path}")


# Example usage
if __name__ == "__main__":
    # Sample training data (SQuAD-style)
    sample_contexts = [
        "Albert Einstein was a German-born theoretical physicist. He developed the theory of relativity. Einstein won the Nobel Prize in Physics in 1921.",
        "The Great Wall of China is one of the most iconic landmarks in the world. It stretches over 13,000 miles. The wall was built to protect against invasions.",
    ]

    sample_questions = [
        "Who developed the theory of relativity?",
        "How long is the Great Wall of China?",
    ]

    sample_answers = [
        {"text": "Albert Einstein", "start": 0},
        {"text": "over 13,000 miles", "start": 92},
    ]

    # Initialize fine-tuner
    print("Initializing QA Fine-Tuner...")
    finetuner = QAFineTuner(model_name="distilbert-base-uncased", epochs=2)

    # Prepare data
    finetuner.prepare_data(sample_contexts, sample_questions, sample_answers, batch_size=2)

    # Train
    finetuner.train()

    # Save model
    finetuner.save_model("./finetuned_qa_model")
    print("Fine-tuning complete!")
