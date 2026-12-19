package micrograd;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * A single neuron that computes a weighted sum of inputs with an optional nonlinearity.
 */
public class Neuron implements Module {

    private static final Random RAND = new Random(1337);

    /** Weights */
    private final List<Value> w = new ArrayList<>();

    /** Bias */
    private final Value b = Value.of(0.0);

    /** nonlinearity */
    private final boolean nonlin;

    private final ActivationFunction activation = ActivationFunction::relu;

    /**
     * Constructs a neuron with the given number of inputs and an optional nonlinearity.
     * @param nin Number of input features.
     * @param nonlin If true, applies ReLU activation.
     */
    public Neuron(int nin, boolean nonlin) {
        this.nonlin = nonlin;
        for (int i = 0; i < nin; i++) {
            this.w.add(Value.of(RAND.nextDouble() * 2 - 1)); // Random weight between -1 and 1
        }
    }

    /**
     * Constructs a neuron with nonlinearity enabled by default.
     * @param nin Number of input features.
     */
    public Neuron(int nin) {
        this(nin, true);
    }

    @Override
    public String toString() {
        // see activation: relu, reluLeaky, elu
        return (nonlin ? "ReLU" : "Linear") + "Neuron(" + w.size() + ")";
    }

    /**
     * Computes the neuron's output given a list of input Values.
     * @param inputs List of input Values.
     * @return The computed output Value.
     */
    public Value forward(List<Value> inputs) {
        if (inputs.size() != w.size()) {
            throw new IllegalArgumentException("Input size does not match number of weights.");
        }
        // act = sum(w[i] * inputs[i]) + b
        Value act = this.b;
        for (int i = 0; i < inputs.size(); i++) {
            act = act.add(w.get(i).mul(inputs.get(i)));
        }
        if (nonlin) {
            //act = act.relu();
            act = activation.apply(act);
        }
        return act;
    }

    @Override
    public List<Value> parameters() {
        final List<Value> params = new ArrayList<>(w);
        params.add(b);
        return params;
    }

}
