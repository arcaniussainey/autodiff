import java.util.ArrayList;
import java.util.Random;

public class Layer {
	Neuron[] neurons;

	Layer(int nin, int nout, Random rng){
		if (nin < 1 || nout < 1){throw new IllegalArgumentException();}
		neurons = new Neuron[nout];
		for (int i=0; i<nout; i++){neurons[i] = new Neuron(nin,rng);}
	}

	// each neuron operates on the SAME set of input values.
	public Value[] forward(Value[] in){
		Value[] ret = new Value[neurons.length];
		for (int i=0; i<neurons.length; i++){
			ret[i] = neurons[i].forward(in);
		}
		return ret;
	}

	public ArrayList<Value> parameters(){
		ArrayList<Value> ret = new ArrayList<>();
		for (Neuron n : neurons){ret.addAll(n.parameters());}
		return ret;
	}
}
