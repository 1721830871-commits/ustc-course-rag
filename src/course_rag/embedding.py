"""CPU encoder for a local BAAI/bge-small-zh-v1.5 model directory."""
import numpy as np
from pathlib import Path

class BGE:
 def __init__(self,path):
  import torch
  from transformers import AutoTokenizer,AutoModel
  torch.set_num_threads(2)
  self.torch=torch;self.path=Path(path)
  self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
  self.model=AutoModel.from_pretrained(path,local_files_only=True).to('cpu').eval()
 def encode(self,texts,query=False):
  vectors=[]
  with self.torch.inference_mode():
   for i in range(0,len(texts),2):
    batch=texts[i:i+2]
    if query:batch=['为这个句子生成表示以用于检索相关文章：'+x for x in batch]
    x=self.tokenizer(batch,truncation=True,padding=True,max_length=512,return_tensors='pt')
    y=self.model(**x).last_hidden_state[:,0]
    vectors.append(self.torch.nn.functional.normalize(y,p=2,dim=1).numpy())
  return np.concatenate(vectors)

