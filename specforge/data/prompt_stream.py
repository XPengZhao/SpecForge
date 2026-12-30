"""Bounded lookahead for shuffled, disk-backed online prompts."""

import random
import threading
from array import array
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor


class IndexedPrompts(Sequence):
    """An immutable payload store with optional stable IDs for ordered capture."""

    ordered = False

    def task_id(self, index):
        return f"prompt{index:012d}" if self.ordered else None


class PromptEpoch(Sequence):
    def __init__(self, prompts, epoch, epochs, seed, *, progress=None):
        self.progress = progress
        self.base = epoch * len(prompts)
        self.prompts = prompts
        self.epoch = epoch
        self.epochs = epochs
        self.skip = 0
        # Same Fisher-Yates draws as shuffling list(enumerate(prompts)).
        self.indices = array("I" if len(prompts) < 2**32 else "Q", range(len(prompts)))
        random.Random(int(seed) + int(epoch)).shuffle(self.indices)
        # Filter AFTER shuffling so the remaining plan retains its relative order.
        if progress is not None and progress.restored:
            self.indices = array(self.indices.typecode, (
                i for i in self.indices if self.base + i not in progress
            ))

    def __len__(self):
        return len(self.indices) - self.skip

    def task_id(self, index):
        original = self.indices[self.skip + index]
        if self.progress is not None:
            return self.progress.task_id(self.base + original)
        if self.epochs == 1:
            return self.prompts.task_id(original)
        return f"epoch{self.epoch:04d}-prompt{original:012d}"

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        original = self.indices[self.skip + index]
        item = self.prompts[original]
        if self.epochs > 1 or self.progress is not None:
            item = dict(item)
            metadata = dict(item.get("metadata") or {})
            if "task_id" in item:
                metadata.setdefault("base_task_id", str(item["task_id"]))
            metadata.update(prompt_index=original, epoch=self.epoch, prompt_epochs=self.epochs)
            item.update(metadata=metadata, task_id=self.task_id(index))
        return item


class PromptPrefetch:
    """One batch in the background while the controller drains the current one."""

    def __init__(self, epoch, controller, size):
        self.epoch = epoch
        self.controller = controller
        self.size = size
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prompt-read")
        self.next_batch = self._submit(0)

    def _submit(self, start):
        if start < len(self.epoch):
            stop = min(start + self.size, len(self.epoch))
            return self.executor.submit(self.epoch.__getitem__, slice(start, stop)), stop
        return None

    def refill(self):
        with self.lock:
            if self.next_batch is None or self.controller.status()["prompts_pending"] >= self.size:
                return
            batch, stop = self.next_batch
            self.controller.ingest_prompts(batch.result())
            self.next_batch = self._submit(stop)

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
