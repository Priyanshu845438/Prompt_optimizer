import torch
from torch.utils.data import Dataset
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score
import numpy as np
import os
import json

# This relative import is correct when running the script as a module.
from .sample_data import TRAIN_DATA

# --- 1. Configuration ---
MODEL_NAME = 'distilbert-base-uncased'
# Define output directory relative to this script's location
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(CURRENT_DIR, '..', 'models', 'nlu_model')


# --- 2. Custom Model for Multi-Task Learning ---
class MultiTaskDistilBert(DistilBertForSequenceClassification):
    def __init__(self, config):
        super().__init__(config)
        self.num_classification_labels = config.num_labels
        self.classifier = torch.nn.Linear(config.dim, self.num_classification_labels)
        self.regressor = torch.nn.Linear(config.dim, 1)
        self.init_weights()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,  # The Trainer passes the dictionary of labels here
        **kwargs  # Accept other potential arguments
    ):
        distilbert_output = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden_state = distilbert_output[0]
        pooled_output = hidden_state[:, 0]
        
        classification_logits = self.classifier(pooled_output)
        regression_output = self.regressor(pooled_output).squeeze(-1)

        loss = None
        if labels is not None:
            regression_labels = labels['regression']
            classification_labels = labels['classification']

            loss_fct_cls = torch.nn.CrossEntropyLoss()
            loss_fct_reg = torch.nn.MSELoss()
            loss_cls = loss_fct_cls(classification_logits.view(-1, self.num_classification_labels), classification_labels.view(-1))
            loss_reg = loss_fct_reg(regression_output.view(-1), regression_labels.view(-1))
            loss = loss_cls + loss_reg

        return (loss, (classification_logits, regression_output))


# --- 3. Custom Dataset ---
class NLUDataset(Dataset):
    def __init__(self, encodings, scores, labels):
        self.encodings = encodings
        self.scores = scores
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = {
            'regression': torch.tensor(self.scores[idx], dtype=torch.float),
            'classification': torch.tensor(self.labels[idx], dtype=torch.long)
        }
        return item

    def __len__(self):
        return len(self.labels)


# --- 4. Metrics Computation Function ---
def compute_metrics(eval_pred):
    predictions, labels_dict = eval_pred
    classification_logits, regression_preds = predictions
    
    classification_labels = labels_dict['classification']
    regression_labels = labels_dict['regression']
    
    classification_preds = np.argmax(classification_logits, axis=1)
    
    acc = accuracy_score(classification_labels, classification_preds)
    rmse = np.sqrt(mean_squared_error(regression_labels, regression_preds))
    return {"accuracy": acc, "rmse": rmse}


# --- 5. Main Training Function ---
def train():
    print("Preparing data...")
    texts = [data[0] for data in TRAIN_DATA]
    quality_scores = [data[1] for data in TRAIN_DATA]
    task_types = [data[2] for data in TRAIN_DATA]

    unique_task_types = sorted(list(set(task_types)))
    task_type_to_id = {label: i for i, label in enumerate(unique_task_types)}
    id_to_task_type = {i: label for i, label in enumerate(unique_task_types)}
    task_type_ids = [task_type_to_id[label] for label in task_types]

    train_texts, val_texts, train_scores, val_scores, train_labels, val_labels = train_test_split(
        texts, quality_scores, task_type_ids, test_size=0.2, random_state=42
    )

    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    train_encodings = tokenizer(train_texts, truncation=True, padding=True)
    val_encodings = tokenizer(val_texts, truncation=True, padding=True)

    train_dataset = NLUDataset(train_encodings, train_scores, train_labels)
    val_dataset = NLUDataset(val_encodings, val_scores, val_labels)

    model = MultiTaskDistilBert.from_pretrained(
        MODEL_NAME, 
        num_labels=len(unique_task_types)
    )

    print("Starting training...")
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=10,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        warmup_steps=10,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_strategy="epoch",
        evaluation_strategy="epoch",
        label_names=["labels"]
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )

    trainer.train()

    print(f"Training complete. Saving model to {OUTPUT_DIR}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    id_to_task_type_str_keys = {str(k): v for k, v in id_to_task_type.items()}
    with open(os.path.join(OUTPUT_DIR, 'task_type_mapping.json'), 'w') as f:
        json.dump(id_to_task_type_str_keys, f)

    print("NLU Model training finished successfully!")


# This block allows the script to be run directly.
if __name__ == "__main__":
    train()