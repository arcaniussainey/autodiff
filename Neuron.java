import java.util.ArrayList;
import java.util.Random;

/**
 * One neuron: tanh(w . x + b)
 *
 * We build it out of Values rather than raw doubles, so the weights
 * pick up gradients for free when we call backward() on a loss.
 */
public class Neuron {
	Value[] w;
	Value b;

	Neuron(int nin, Random rng){
		w = new Value[nin];
		for (int i = 0; i < nin; i++){
			w[i] = new Value(rng.nextDouble() * 2 - 1); // uniform in (-1, 1)
		}
		b = new Value(0);
	}

	public Value forward(Value[] x){
		if (x.length != w.length){throw new IllegalArgumentException("Wrong amnt of inputs");}
		Value sum = b;
		for (int i = 0; i < w.length; i++){
			sum = sum.add(w[i].mul(x[i]));
		}
		return sum.tanh();
	}

	public ArrayList<Value> parameters(){
		ArrayList<Value> ret = new ArrayList<>();
		for (Value v : w){ret.add(v);}
		ret.add(b);
		return ret;
	}
}
