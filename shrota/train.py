"""Rebuild the optional tiny ranker with python -m shrota.train."""
from pathlib import Path

import numpy as np

from .neural import candidates, WINDOW, RATE


def examples(rng):
    t = np.arange(WINDOW)/RATE
    f = rng.uniform(105, 650, (256, 1))
    x = rng.normal(size=(256, WINDOW))*rng.uniform(0, .45, (256, 1))
    for k in range(1, 7):
        amp = rng.uniform(.35, 1.1, (256, 1))/k**.6
        x += amp*np.sin(2*np.pi*f*t*k+rng.uniform(0, 6.28, (256, 1)))
    x += rng.uniform(0, 1.6, (256, 1))*np.sin(2*np.pi*rng.uniform(65, 135, (256, 1))*t)
    x[:32] = rng.normal(size=(32, WINDOW))
    hz, inputs = candidates(x)
    target = abs(hz/f-1) < .022
    target[:32] = False
    return inputs.reshape(-1, inputs.shape[-1]), target.flatten().astype(float)


def train():
    rng = np.random.default_rng(17)
    w = rng.normal(0, .2, (26, 16))
    bias = np.zeros(16)
    v = rng.normal(0, .2, 16)
    out = np.zeros(())
    for _ in range(400):
        x, y = examples(rng)
        hidden = np.tanh(np.einsum("ij,jk->ik", x, w)+bias)
        error = (1/(1+np.exp(-(np.einsum("ij,j->i", hidden, v)+out)))-y)*.25/len(y)
        grad = error[:, None]*v*(1-hidden**2)
        w -= np.einsum("ij,ik->jk", x, grad)
        bias -= grad.sum(axis=0)
        v -= np.einsum("ij,i->j", hidden, error)
        out -= error.sum()
    np.savez(Path(__file__).with_name("ranker.npz"), w=w, bias=bias, v=v, out=out)


if __name__ == "__main__":
    train()
