import numpy as np
import torch
import torch.utils.data as data
from sklearn.preprocessing import normalize

class EmbDataset(data.Dataset):

    def __init__(self,data_path):

        self.data_path = data_path
        # Load .npy file saved with np.save()
        self.embeddings = np.load(data_path)
        # self.embeddings = normalize(np.load(data_path)['embeddings'], norm='l2', axis=1)
        
        self.dim = self.embeddings.shape[-1]
        print(self.dim)
        print(self.embeddings.shape)

    def __getitem__(self, index):
        emb = self.embeddings[index]
        tensor_emb=torch.FloatTensor(emb)
        return tensor_emb, index

    def __len__(self):
        return len(self.embeddings)
