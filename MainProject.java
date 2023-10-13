import java.util.ArrayList;
import java.util.Random;
import java.util.function.Function;

public class MainProject {

	/*
	 * The way we check our gradients are right is by not using the graph at all.
	 * Nudging x by a tiny h in both directions and watching the output gives us
	 * the slope directly:
	 *
	 *      f'(x) ~= ( f(x+h) - f(x-h) ) / 2h
	 *
	 * It's slow and a bit noisy, which is why we don't train with it, but it
	 * has no way of sharing our bugs.
	 */
	static double numericGrad(Function<Value, Value> f, double x){
		double h = 1e-6;
		return (f.apply(new Value(x + h)).data - f.apply(new Value(x - h)).data) / (2 * h);
	}

	static void gradCheck(String label, Function<Value, Value> f, double x){
		Value in = new Value(x);
		Value out = f.apply(in);
		out.backward();

		double numeric = numericGrad(f, x);
		System.out.println(label + " at x=" + x);
		System.out.println("    autodiff: " + in.grad + "  numeric: " + numeric);
	}

	public static void main(String[] args){
		// x is used twice, so its gradient is the sum of both paths: y + 1 = 4
		Value x = new Value(2);
		Value y = new Value(3);
		Value z = x.mul(y).add(x);
		z.backward();
		System.out.println("z = " + z.data + ", dz/dx = " + x.grad + ", dz/dy = " + y.grad);
		System.out.println();

		gradCheck("tanh(x^2 - 3x)", v -> v.pow(2).sub(v.mul(3)).tanh(), 0.7);
		gradCheck("relu(x) * x", v -> v.relu().mul(v), 1.5);
		gradCheck("(x*x*x)^2", v -> v.mul(v).mul(v).pow(2), -0.9);
		System.out.println();


		// tiny training run: learn "both inputs positive" from four points
		double[][] xs = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
		double[] ys = {1, -1, -1, -1};

		Neuron n = new Neuron(2, new Random(42));
		ArrayList<Value> params = n.parameters();

		for (int step = 0; step <= 100; step++){
			Value loss = new Value(0);
			for (int i = 0; i < xs.length; i++){
				Value pred = n.forward(new Value[]{new Value(xs[i][0]), new Value(xs[i][1])});
				loss = loss.add(pred.sub(new Value(ys[i])).pow(2));
			}

			loss.zeroGrad();
			loss.backward();

			for (Value p : params){
				p.data -= 0.1 * p.grad; // adjust the value in the direction opposite to its grad
			}

			if (step % 20 == 0){
				System.out.println("step " + step + " loss " + loss.data);
			}
		}

		MLP net = new MLP(2,new Random(8),4,1);
		System.out.println("XOR");
		trainXOR(net,400);
	}

	static double trainXOR(MLP net, int steps){
		double[][] xs = {{1,1},{1,-1},{-1,1},{-1,-1}};
		double[] ys = {-1,1,1,-1};
		double ret = 0;
		for (int s=0; s<steps; s++){
			Value loss = new Value(0);
			for (int i=0; i<xs.length; i++){
				Value out = net.forward(new Value[]{new Value(xs[i][0]),new Value(xs[i][1])})[0];
				loss = loss.add(out.sub(new Value(ys[i])).pow(2));
			}
			loss.zeroGrad();
			loss.backward();
			for (Value p : net.parameters()){p.data -= .1*p.grad;}
			ret = loss.data;
			if (s%100 == 0){System.out.println(s + ": " + ret);}
		}
		return ret;
	}
}
