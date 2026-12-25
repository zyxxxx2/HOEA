"""Synthetic stream with cached prices, predictions and a toy ridge router."""
from hoea.policy import Policy, Clock
from tests.test_frozen_c_depth_stream import record, router


def arrivals():
    for _ in range(5):
        item = record()
        item.pop('direct')
        gains = {}
        for k, menu in item['paid'].items():
            menu.pop('labels')
            gains[int(k)] = {1: 0.5}
        yield item, gains


if __name__ == '__main__':
    for name, kwargs in [('Fixed', dict(depth=2)), ('Dynamic', dict(router=router()))]:
        policy = Policy(10, Clock(.001, .1), **kwargs)
        print(name)
        for item, gains in arrivals():
            t = policy.step(item, gains)
            print(t['reason'], 'k=', t['k'], 'm=', t['m'], 'spent=', t['spent'])
