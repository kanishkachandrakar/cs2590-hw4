import os
import torch
from transformers import T5ForConditionalGeneration
from load_data import load_t5_data
from utils import save_queries_and_records
from train_t5 import _generate_queries

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

checkpoint_path = 'checkpoints/ft_experiments/experiment/best_model.pt'
model = T5ForConditionalGeneration.from_pretrained('google-t5/t5-small')
model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

_, dev_loader, test_loader = load_t5_data(batch_size=16, test_batch_size=16)

os.makedirs('results', exist_ok=True)
os.makedirs('records', exist_ok=True)

class Args:
    finetune = True
    experiment_name = 'experiment'

all_queries, _ = _generate_queries(Args(), model, test_loader)
save_queries_and_records(all_queries, 'results/t5_ft_experiment_test.sql', 'records/t5_ft_experiment_test.pkl')
print(f"Test done. Generated {len(all_queries)} queries.")
