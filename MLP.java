import java.util.ArrayList;
import java.util.Random;

/*
 * If our input is 2 values, and we have layers of sizes 3, 4, 1:
 *
 *      2 -> 3 -> 4 -> 1
 *
 * the output of each layer is the input of the next. We don't need
 * any sort of explicit links between neurons for this, the Values
 * have references to each other as a result of the operations.
 */
public class MLP {
	Layer[] layers;

	MLP(int nin, Random rng, int... sizes){
		if (sizes.length == 0){throw new IllegalArgumentException();}
		layers = new Layer[sizes.length];
		for (int i=0; i<sizes.length; i++){
			layers[i] = new Layer(nin,sizes[i],rng);
			nin = sizes[i];
		}
	}

	public Value[] forward(Value[] in){
		for (Layer l : layers){in = l.forward(in);}
		return in;
	}

	public ArrayList<Value> parameters(){
		ArrayList<Value> ret = new ArrayList<>();
		for (Layer l : layers){ret.addAll(l.parameters());}
		return ret;
	}
}
