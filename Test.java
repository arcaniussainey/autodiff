import java.util.Random;

public class Test {
	static void check(double a, double b){
		if (Math.abs(a-b) > 1e-5 || Double.isNaN(a)){throw new AssertionError(a + " != " + b);}
	}
	public static void main(String[] args){
		Value x = new Value(2);
		Value z = x.mul(x).add(x).pow(2);
		z.backward();
		check(x.grad,60);
		z.backward();
		check(x.grad,120);
		z.zeroGrad();
		z.backward();
		check(x.grad,60);
		check(MainProject.numericGrad(v -> v.tanh().mul(v),0.3),
			grad(new Value(.3)));
		MLP net = new MLP(2,new Random(8),4,1);
		if (!(MainProject.trainXOR(net,400) < .1)){throw new AssertionError("XOR");}
		for (int a=-1; a<=1; a+=2){
			for (int b=-1; b<=1; b+=2){
				double val = net.forward(new Value[]{new Value(a),new Value(b)})[0].data;
				if (val*(-a*b) <= 0){throw new AssertionError("Wrong sign");}
			}
		}
	}
	static double grad(Value x){x.tanh().mul(x).backward(); return x.grad;}
}
