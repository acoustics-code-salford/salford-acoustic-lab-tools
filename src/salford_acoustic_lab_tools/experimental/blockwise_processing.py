import numpy as np

from ..common.common_functions import pad


class BlockStream:

    def __init__(self, data, block_size = 256):
        self.sample_index = 0
        self.block_index = 0
        self.block_size = block_size
        self.num_blocks = np.ceil(np.max(data.shape) / self.block_size)
        self.end_sample_index = int(self.block_size * self.num_blocks)
        if np.max(data.shape) < self.end_sample_index:
            self.data = pad(data, self.end_sample_index, direction="end")
        else:
            self.data = data

    def __iter__(self):
        return self
    
    def __next__(self):
        return self.next()

    def next(self):
        if self.block_index < self.num_blocks:
            out_block = self.data[self.sample_index : (self.sample_index + self.block_size)]
            self.block_index += 1
            self.sample_index += self.block_size
            return out_block
        raise StopIteration()


class OverlapAdd:
    def __init__(self, process_function, blocks = 3, block_size = 256):
        self.blocks = blocks
        self.block_size = block_size
        self.overlap = np.zeros(block_size)
        self.process_function = process_function

    def process(self, kwargs):
        result = np.asarray(self.process_function(**kwargs))

        if result.size < 2 * self.block_size:
            result = np.pad(
                result,
                (0, 2 * self.block_size - result.size),
            )

        output = self.overlap + result[:self.block_size]
        self.overlap = result[self.block_size:2 * self.block_size].copy()
        return output