import os
import torch
from transformers import T5ForConditionalGeneration
from load_data import load_t5_data
from utils import save_queries_and_records, compute_metrics
from train_t5 import _generate_queries

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

checkpoint_path = 'checkpoints/ft_experiments/experiment/best_model.pt'
model = T5ForConditionalGeneration.from_pretrained('google-t5/t5-small')
model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

_, dev_loader, _ = load_t5_data(batch_size=16, test_batch_size=16)

os.makedirs('results', exist_ok=True)
os.makedirs('records', exist_ok=True)

class Args:
    finetune = True
    experiment_name = 'experiment'

all_queries, _ = _generate_queries(Args(), model, dev_loader)
save_queries_and_records(all_queries, 'results/t5_ft_experiment_dev.sql', 'records/t5_ft_experiment_dev.pkl')

sql_em, record_em, record_f1, error_msgs = compute_metrics(
    'data/dev.sql', 'results/t5_ft_experiment_dev.sql',
    'records/ground_truth_dev.pkl', 'records/t5_ft_experiment_dev.pkl'
)
error_rate = sum(1 for e in error_msgs if e) / len(error_msgs)

print(f"Record F1:    {record_f1:.4f}")
print(f"Record EM:    {record_em:.4f}")
print(f"SQL EM:       {sql_em:.4f}")
print(f"Error rate:   {error_rate*100:.2f}%")
