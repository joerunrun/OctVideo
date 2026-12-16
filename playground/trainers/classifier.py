import torch
import torch.distributed as dist
import torch.nn.functional as F
from .basic import BasicTrainer
from functools import partial
from contextlib import nullcontext


def _topk_acc(logits, label, k):
    k = min(int(k), int(logits.shape[1]))
    pred = logits.topk(k, dim=1).indices
    return pred.eq(label.view(-1, 1)).any(dim=1).float().mean()


def _batch_token_counts(image):
    meta = getattr(image, "meta", None)
    batch_n_token = getattr(meta, "batch_n_token", None)
    if batch_n_token is None:
        return None
    return batch_n_token.reshape(-1).float()


class ClassifierTrainer(BasicTrainer):
    """
    Trainer for standard image classification tasks.

    Expects:
        - models dict contains a single model keyed as 'model'
        - each data batch is a dict with 'image' and 'label' keys
    """

    def training_losses(self, image, label):
        model = self.training_models['model']
        logits = model(image)
        loss = F.cross_entropy(logits, label)
        acc = (logits.argmax(1) == label).float().mean()
        status = {
            'acc': acc,
            'top5_acc': _topk_acc(logits, label, 5),
        }
        token_counts = _batch_token_counts(image)
        if token_counts is not None:
            status['avg_tokens'] = token_counts.mean()
        return {'loss': loss}, status

    def run_snapshot(self, num_samples, batch_size=4, verbose=False, **kwargs):
        return {}

    @torch.no_grad()
    def evaluate(self, **kwargs):
        if self.val_dataset is None or not hasattr(self, 'val_dataloader'):
            return
        model = self.models['model']
        model.eval()
        correct1 = correct5 = total = 0
        token_sum = 0.0
        token_count = 0
        amp_context = partial(torch.autocast, device_type='cuda', dtype=self.mix_precision_dtype) if self.mix_precision_mode == 'amp' else nullcontext
        with amp_context():
            for batch in self.val_dataloader:
                image = batch['image'].to(self.device)
                label = batch['label'].to(self.device)
                logits = model(image)
                pred = logits.argmax(1)
                correct1 += (pred == label).sum().item()
                correct5 += logits.topk(min(5, logits.shape[1]), dim=1).indices.eq(
                    label.view(-1, 1)
                ).any(dim=1).sum().item()
                total += label.size(0)
                token_counts = _batch_token_counts(image)
                if token_counts is not None:
                    token_sum += token_counts.sum().item()
                    token_count += token_counts.numel()
        model.train()

        stats = torch.tensor(
            [correct1, correct5, total, token_sum, token_count],
            device=self.device,
            dtype=torch.float64,
        )
        if dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)

        correct1, correct5, total, token_sum, token_count = stats.tolist()
        acc = correct1 / total if total > 0 else 0.0
        top5_acc = correct5 / total if total > 0 else 0.0
        avg_tokens = token_sum / token_count if token_count > 0 else None
        if self.is_master:
            msg = (
                f'\n[Step {self.step}] Val Accuracy: top1={acc:.4f}, '
                f'top5={top5_acc:.4f} ({int(correct1)}/{int(total)})'
            )
            if avg_tokens is not None:
                msg += f', avg_tokens={avg_tokens:.1f}'
            print(msg)
            self.writer.add_scalar('val/accuracy', acc, self.step)
            self.writer.add_scalar('val/top5_acc', top5_acc, self.step)
            if avg_tokens is not None:
                self.writer.add_scalar('val/avg_tokens', avg_tokens, self.step)

    def on_training_start(self):
        # self.evaluate()
        return

    def on_training_end(self):
        self.evaluate()
