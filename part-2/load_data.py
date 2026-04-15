import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt', quiet=True)
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0
TASK_PREFIX = "translate English to SQL: "
MAX_INPUT_LEN  = 128
MAX_TARGET_LEN = 512

TOKENIZER = T5TokenizerFast.from_pretrained('google-t5/t5-small')
BOS_ID    = TOKENIZER.pad_token_id

class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        self.split     = split
        self.tokenizer = TOKENIZER
        self.bos_id    = BOS_ID
        self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        nl_path  = os.path.join(data_folder, f'{split}.nl')
        sql_path = os.path.join(data_folder, f'{split}.sql')
 
        with open(nl_path, 'r') as f:
            nl_lines = [line.strip() for line in f if line.strip()]
 
        self.encoder_ids  = []
        self.encoder_mask = []
        self.decoder_ids  = []
 
        for nl in nl_lines:
            enc = tokenizer(
                TASK_PREFIX + nl,
                max_length=MAX_INPUT_LEN,
                truncation=True,
                padding=False,
            )
            self.encoder_ids.append(enc['input_ids'])
            self.encoder_mask.append(enc['attention_mask'])
 
        if split != 'test':
            with open(sql_path, 'r') as f:
                sql_lines = [line.strip() for line in f if line.strip()]
 
            for sql in sql_lines:
                dec = tokenizer(
                    sql,
                    max_length=MAX_TARGET_LEN,
                    truncation=True,
                    padding=False,
                )
                self.decoder_ids.append(dec['input_ids'])
        else:
            self.decoder_ids = [None] * len(self.encoder_ids)
 
    def __len__(self):
        return len(self.encoder_ids)

    def __getitem__(self, idx):
        return (
            self.encoder_ids[idx],
            self.encoder_mask[idx],
            self.decoder_ids[idx],
        )
 

def normal_collate_fn(batch):
    enc_ids_list, enc_mask_list, labels_list = zip(*batch)
 
    enc_ids  = pad_sequence([torch.tensor(x, dtype=torch.long) for x in enc_ids_list],
                             batch_first=True, padding_value=PAD_IDX)
    enc_mask = pad_sequence([torch.tensor(x, dtype=torch.long) for x in enc_mask_list],
                             batch_first=True, padding_value=0)
 
    dec_inputs_list  = []
    dec_targets_list = []
    for labels in labels_list:
        labels_t = torch.tensor(labels, dtype=torch.long)
        shifted  = torch.cat([torch.tensor([BOS_ID], dtype=torch.long), labels_t[:-1]])
        dec_inputs_list.append(shifted)
        dec_targets_list.append(labels_t)
 
    dec_inputs  = pad_sequence(dec_inputs_list,  batch_first=True, padding_value=PAD_IDX)
    dec_targets = pad_sequence(dec_targets_list, batch_first=True, padding_value=PAD_IDX)
 
    initial_decoder_inputs = torch.full((len(batch),), BOS_ID, dtype=torch.long)
 
    return enc_ids, enc_mask, dec_inputs, dec_targets, initial_decoder_inputs
 

def test_collate_fn(batch):
    enc_ids_list, enc_mask_list, _ = zip(*batch)
 
    enc_ids  = pad_sequence([torch.tensor(x, dtype=torch.long) for x in enc_ids_list],
                             batch_first=True, padding_value=PAD_IDX)
    enc_mask = pad_sequence([torch.tensor(x, dtype=torch.long) for x in enc_mask_list],
                             batch_first=True, padding_value=0)
 
    initial_decoder_inputs = torch.full((len(batch),), BOS_ID, dtype=torch.long)
 
    dummy = torch.zeros(len(batch), 1, dtype=torch.long)
 
    return enc_ids, enc_mask, dummy, dummy, initial_decoder_inputs

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, 'train.nl'))
    train_y = load_lines(os.path.join(data_folder, 'train.sql'))
    dev_x   = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_y   = load_lines(os.path.join(data_folder, 'dev.sql'))
    test_x  = load_lines(os.path.join(data_folder, 'test.nl'))
    return train_x, train_y, dev_x, dev_y, test_x