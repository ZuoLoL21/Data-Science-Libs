from typing import List

import pandas as pd
import tensorflow as tf
import numpy as np


class TimeSeriesGeneratorXY:
    """
    Generates timeseries data from two list of shape (data, C, ...) (x, y)

    Returns all the timeframes

    Transforms a List of shape (x, c, ...) and (x, c_1, ...) to (batch_size, numb_unrolling, c, ...), (batch_size, numb_unrolling, c_1, ...)

    """
    AcceptableTypes = np.ndarray|List|pd.Series|pd.DataFrame
    def __init__(self, xs:AcceptableTypes, ys:AcceptableTypes, batch_size:int, num_unroll:int, seed:int=None):
        """
        Initializes a generator that generates timeseries data from two list of shape (data, C, ...)

        :param xs: The input list of shape (x, c, ...)
        :param ys: The target list of shape (x, c, ...)
        :param batch_size: The batch size
        :param num_unroll: The number of unrolling (timesteps)
        :param seed: Force a random seed
        """
        if len(xs) != len(ys):
            raise UserWarning("xs and ys must have same length")

        self._xs = np.array(xs)
        self._ys = np.array(ys)

        self._batch_size = batch_size
        self._num_unroll = num_unroll

        self._data_length = len(self._xs)
        self._steps_per_epoch = max(
            1, (self._data_length - self._num_unroll) // self._batch_size
        )
        self._max_valid_cursor = self._data_length - self._num_unroll - 1

        self._rng = np.random.default_rng(seed)

        self._reset_indices()

    def _next_batch(self):
        out_of_bounds = self._cursor > self._max_valid_cursor
        if np.any(out_of_bounds):
            num_to_reset = np.sum(out_of_bounds)
            self._cursor[out_of_bounds] = self._rng.integers(
                0, self._max_valid_cursor + 1, size=num_to_reset
            )

        batch_data = self._xs[self._cursor]
        batch_labels = self._ys[self._cursor + 1]

        self._cursor = self._cursor + 1

        return batch_data, batch_labels

    def unroll_batches(self):
        unroll_data, unroll_labels = [], []
        for ui in range(self._num_unroll):
            data, labels = self._next_batch()
            unroll_data.append(data)
            unroll_labels.append(labels)

        def transpose_data(to_transpose):
            to_transpose = tf.convert_to_tensor(to_transpose)
            if data.ndim == 1:
                to_transpose = tf.expand_dims(to_transpose, 2)
            return tf.transpose(
                to_transpose, perm=[1, 0, *list(range(2, to_transpose.ndim))]
            )

        unroll_data = transpose_data(unroll_data)
        unroll_labels = transpose_data(unroll_labels)

        return unroll_data, unroll_labels

    def _reset_indices(self):
        self._cursor = self._rng.integers(0, self._max_valid_cursor, self._batch_size)

    def as_generator(self, epochs=None):
        def generator():
            for _ in range(epochs):
                self._reset_indices()
                for _ in range(self._steps_per_epoch):
                    yield self.unroll_batches()

        def infinite_generator():
            while True:
                self._reset_indices()
                for _ in range(self._steps_per_epoch):
                    yield self.unroll_batches()

        return infinite_generator if epochs is None else generator


def main():
    data_generator = TimeSeriesGeneratorXY(
        np.repeat(np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float), 2).reshape(
            -1, 2
        ),
        np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float),
        10,
        5,
        seed=42,
    )
    inputs, outputs = data_generator.unroll_batches()
    print(inputs, outputs)

    data_generator = TimeSeriesGeneratorXY(
        np.repeat(np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float), 2).reshape(
            -1, 2
        ),
        np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float),
        10,
        5,
        seed=42,
    )
    inputs2, outputs2 = data_generator.unroll_batches()
    print(
        "Reproducable?: ",
        np.array_equal(inputs2, inputs) and np.array_equal(outputs2, outputs),
    )


if __name__ == "__main__":
    main()
