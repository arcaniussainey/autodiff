# Autodiff

I'd like to try implementing the mechanisms for differentiation before making an actual NN. In particular, what is it that we need to retain when we operate on a number, such that we can later call something like backward() on the result? For now we'll just operate on scalars.

## Using The Project

```
javac *.java
java MainProject
```

`MainProject` checks the gradients on a few expressions against finite differences, then trains a single neuron on a four point dataset.

## Making The Project

So what's the smallest thing that can compute gradients? A number which remembers how it was made.

```
public class Value {
    double data;
    double grad;
}
```

Consider the above class. If we just store a value and its derivative then we have no real way of knowing what we need to differentiate it with respect to. We also need references to the Values used to produce it, and to know what operation was performed on them. This lets us construct a graph just by doing arithmetic.

We can work backwards through this graph using the chain rule. Ie: if c = a*b, dc/da = b, but we also need to multiply this by the derivative of our final result with respect to c. Notably if a was used elsewhere in the graph, we need to ADD to its grad rather than assign it. We also can't propagate a node's grad until we've gotten the contributions from all the nodes that use it. This is why we get a topological ordering and traverse it backwards.

Beyond that, we need some way to know we've got it right. Finite differences are slow and noisy but are completely independent of our graph, so they can't share a bug with it.

### What's not here yet

- `Layer` and an MLP. A single neuron can't learn XOR, which is the obvious next test.
- Scalars are slow. Eventually this wants tensors, but we should understand the scalar version first.
- Other operations (exp, log) and a softmax + cross entropy loss.
- The recursive topological sort will overflow the stack on very deep graphs.
