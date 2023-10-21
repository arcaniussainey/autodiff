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

- Scalars are slow. Eventually this wants tensors, but we should understand the scalar version first.
- Other operations (exp, log) and a softmax + cross entropy loss.
- The recursive topological sort will overflow the stack on very deep graphs.


## Multiple layers


Class representing a value and the operation used to produce it.

Every arithmetic operation returns a new Value pointing back at its
operands, so a whole calculation becomes a graph. Once we have the
graph we can walk it backwards and work out how much each input
contributed to the output (the gradient).

Ie: for z = x*y + x, with x=2 and y=3

x ──┬──[*]── t ──[+]── z
y ──┘          x ──┘

dz/dx = y + 1 = 4. Notably x appears twice in the graph, so its
gradient has to be the SUM of what comes back along each path.
That's why every update below uses += rather than =.


Given layers of sizes 4,1 and 2 inputs, the first layer has 4 neurons which each take 2 values. The next has one neuron taking all 4 of the outputs. Our graph is made during forward(), rather than linking each neuron to each other neuron in advance.

When we call backward twice on a graph, we want to add to the gradients of the inputs twice, not add the old intermediate gradients too. So we clear the intermediate grads before traversing it. We still need zeroGrad() if we want to get rid of the previous input gradients.

`javac *.java && java Test` checks some derivatives and that the network learns XOR.
