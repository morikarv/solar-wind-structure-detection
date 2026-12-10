"""Population metrics: each conditional task uses its own valid-example count."""
import numpy as np


class LossParts(tuple):
    def __new__(cls, values, statistics):
        result = super().__new__(cls, values)
        result.statistics = statistics
        return result


class LossAccumulator:
    def __init__(self, state=None):
        self.examples = 0
        self.mode = None
        self.legacy_total = np.zeros(6)
        self.objectness_sum = self.classification_sum = self.lag_sum = 0.
        self.positives = 0
        self.fine = {}
        self.router_sum = None
        self.router_balance = 0.
        if state is not None:
            self.__dict__.update(state)
            self.legacy_total = np.asarray(self.legacy_total, dtype=float)
            if self.router_sum is not None:
                self.router_sum = np.asarray(self.router_sum, dtype=float)

    def update(self, values, size, statistics=None):
        mode = 'conditional_population_v2' if statistics is not None else 'sample_mean'
        if self.mode is not None and self.mode != mode:
            raise ValueError('Loss aggregation changed inside an interval')
        self.mode = mode
        self.examples += size
        if statistics is None:
            self.legacy_total += np.asarray(values) * size
            return
        s = statistics
        self.objectness_sum += s['objectness_sum']
        self.classification_sum += s['classification_sum']
        self.lag_sum += s['lag_sum']
        self.positives += s['positives']
        for parent, (total, count) in s['fine'].items():
            old_total, old_count = self.fine.get(parent, (0., 0))
            self.fine[parent] = (old_total+total, old_count+count)
        usage = np.asarray(s['router_sum'], dtype=float)
        if self.router_sum is None:
            self.router_sum = np.zeros_like(usage)
            self.router_balance = s['router_balance']
        if s['router_balance'] != self.router_balance:
            raise ValueError('Router loss coefficient changed inside an interval')
        self.router_sum += usage

    def values(self):
        if not self.examples:
            raise ValueError('No examples to aggregate')
        if self.mode == 'sample_mean':
            return self.legacy_total/self.examples
        lo = self.objectness_sum/self.examples
        lc = self.classification_sum/self.positives if self.positives else 0.
        ll = self.lag_sum/self.positives if self.positives else 0.
        lf = sum(total/count for total,count in self.fine.values() if count)
        usage = self.router_sum/self.examples
        lb = float(np.square(usage-1/len(usage)).mean())
        return np.asarray([lo+lc+ll+lf+self.router_balance*lb, lo, lc, ll, lf, lb])

    def state_dict(self):
        return {**self.__dict__, 'legacy_total':self.legacy_total.tolist(),
                'router_sum':None if self.router_sum is None else self.router_sum.tolist()}
