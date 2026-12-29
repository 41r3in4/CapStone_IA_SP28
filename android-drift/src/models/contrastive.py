"""Chen hierarchical contrastive classifier for frozen B0."""

import sys
from pathlib import Path
import numpy as np
import torch

# Upstream uses absolute imports between its modules.
source = Path(__file__).resolve().parents[2] / "vendor/active-learning"
sys.path.insert(0, str(source))
try:
    from model import SimpleEncClassifier
    from losses import HiDistanceXentLoss
    from samplers import HalfSampler
finally:
    sys.path.pop(0)


class Chen:
    def __init__(self, seed, epochs):
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.epochs = epochs

    def fit(self, x, families):
        self.model = SimpleEncClassifier([x.shape[1],512,384,256,128],
                                         [128,100,100,2], verbose=0).to(self.device)
        opt = torch.optim.SGD(self.model.parameters(), lr=.003)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, 10, gamma=.95)
        criterion = HiDistanceXentLoss()
        batches = torch.utils.data.BatchSampler(HalfSampler(families, 1024), 1024, False)
        self.history = []
        for epoch in range(self.epochs):
            total = correct_positive = positives = 0
            epoch_loss = 0.0
            for ids in batches:
                inputs = torch.from_numpy(x[ids].toarray()).to(self.device)
                labels = torch.tensor(families[ids], device=self.device)
                binary = torch.nn.functional.one_hot((labels != 0).long(), 2).float()
                opt.zero_grad()
                z, _, probs = self.model(inputs)
                loss, _, _ = criterion(100, probs, binary, z, labels)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite Chen loss")
                with torch.no_grad():
                    total += len(ids)
                    positives += int((labels != 0).sum())
                    correct_positive += int(((labels != 0) & (probs.argmax(1) == 1)).sum())
                    epoch_loss += loss.item() * len(ids)
                loss.backward()
                opt.step()
            self.history.append(dict(epoch=epoch+1, loss=epoch_loss/total,
                                     train_recall=correct_positive/max(positives,1)))
            scheduler.step()
            print("Chen epoch", epoch+1, flush=True)
        self.model.eval()

    @torch.no_grad()
    def decision_scores(self, x):
        return np.concatenate([self.model(torch.from_numpy(
            x[i:i+512].toarray()).to(self.device))[2][:,1].cpu().numpy()
            for i in range(0, x.shape[0], 512)])

    def predict(self, x):
        return (self.decision_scores(x) > .5).astype(int)
