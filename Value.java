import java.util.ArrayList;
import java.util.HashSet;

/**
 * Class representing a value and the operation used to produce it.
 *
 * Every arithmetic operation returns a new Value pointing back at its
 * operands, so a whole calculation becomes a graph. Once we have the
 * graph we can walk it backwards and work out how much each input
 * contributed to the output (the gradient).
 *
 * Ie: for z = x*y + x, with x=2 and y=3
 *
 *      x ──┬──[*]── t ──[+]── z
 *      y ──┘          x ──┘
 *
 * dz/dx = y + 1 = 4. Notably x appears twice in the graph, so its
 * gradient has to be the SUM of what comes back along each path.
 * That's why every update below uses += rather than =.
 */
public class Value {
	double data;
	double grad;
	String op;          // operation used to create this Value, "" if there wasn't one
	Value a;            // operands, b is null for unary ops
	Value b;
	double exponent;    // only used by pow

	Value(double data){
		this.data = data;
		this.grad = 0;
		this.op = "";
	}

	private Value(double data, String op, Value a, Value b){
		this(data);
		this.op = op;
		this.a = a;
		this.b = b;
	}


	public Value add(Value o){
		return new Value(this.data + o.data, "+", this, o);
	}

	public Value mul(Value o){
		return new Value(this.data * o.data, "*", this, o);
	}

	// overload these such that the user doesn't need to make a Value for a literal
	public Value add(double o){return this.add(new Value(o));}
	public Value mul(double o){return this.mul(new Value(o));}

	public Value neg(){return this.mul(-1);}
	public Value sub(Value o){return this.add(o.neg());}

	public Value pow(double n){
		Value ret = new Value(Math.pow(this.data, n), "pow", this, null);
		ret.exponent = n;
		return ret;
	}

	public Value tanh(){
		return new Value(Math.tanh(this.data), "tanh", this, null);
	}

	public Value relu(){
		return new Value(this.data > 0 ? this.data : 0, "relu", this, null);
	}


	/**
	 * Pushes this node's gradient back to its operands (the chain rule).
	 * Assumes this.grad is already complete, ie: every node which uses
	 * this one has already been propagated.
	 */
	private void propagate(){
		switch (op){
			case "+":
				a.grad += grad;
				b.grad += grad;
				break;
			case "*":
				// d(a*b)/da = b, and vice versa
				a.grad += b.data * grad;
				b.grad += a.data * grad;
				break;
			case "pow":
				a.grad += exponent * Math.pow(a.data, exponent - 1) * grad;
				break;
			case "tanh":
				// we can use our own output here, d(tanh x)/dx = 1 - tanh(x)^2
				a.grad += (1 - data * data) * grad;
				break;
			case "relu":
				a.grad += (data > 0 ? 1 : 0) * grad;
				break;
		}
		// no operands to propagate to if this is a leaf
	}

	/*
	 * Orders the graph so every node comes AFTER the nodes it was built from.
	 * Going through the list backwards then guarantees a node's gradient
	 * is complete before we propagate it.
	 */
	private static void build_order(Value v, HashSet<Value> seen, ArrayList<Value> order){
		if (v == null || seen.contains(v)){return;}
		seen.add(v);

		build_order(v.a, seen, order);
		build_order(v.b, seen, order);
		order.add(v);
		// HashSet uses identity here, we never override equals/hashCode
	}

	/**
	 * Fills in grad for every node this value depends on.
	 * Leaves accumulate gradients. Intermediate values need to be reset
	 * before each traversal, else we propagate their old gradients too.
	 */
	public void backward(){
		ArrayList<Value> order = new ArrayList<>();
		build_order(this, new HashSet<>(), order);

		for (Value v : order){
			if (!v.op.equals("")){v.grad = 0;}
		}
		if (this.op.equals("")){this.grad += 1;}
		else {this.grad = 1;} // d(this)/d(this)

		for (int i = order.size() - 1; i >= 0; i--){
			order.get(i).propagate();
		}
	}

	public void zeroGrad(){
		ArrayList<Value> order = new ArrayList<>();
		build_order(this, new HashSet<>(), order);

		for (Value v : order){v.grad = 0;}
	}

	public String toString(){
		return "Value(data=" + data + ", grad=" + grad + ")";
	}
}
