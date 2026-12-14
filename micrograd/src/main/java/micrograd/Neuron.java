package micrograd;

import java.util.ArrayList;
import java.util.List;

/**
 * A single neuron that computes a weighted sum of inputs with an optional nonlinearity.
 */
public class Neuron implements Module {

    /** Weights */
    private final List<Value> w;

    /** Bias */
    private final Value b;

    /** nonlinearity */
    private final boolean nonlin;

    /**
     * Constructs a neuron with the given number of inputs and an optional nonlinearity.
     * @param nin Number of input features.
     * @param nonlin If true, applies ReLU activation.
     */
    public Neuron(int nin, boolean nonlin) {
        this.nonlin = nonlin;
        this.w = new ArrayList<>();
        for (int i = 0; i < nin; i++) {
            this.w.add(Value.of(Math.random() * 2 - 1)); // Random weight between -1 and 1
        }
        this.b = Value.of(0.0);
    }

    /**
     * Constructs a neuron with nonlinearity enabled by default.
     * @param nin Number of input features.
     */
    public Neuron(int nin) {
        this(nin, true);
    }

    /**
     * Computes the neuron's output given a list of input Values.
     * @param x List of input Values.
     * @return The computed output Value.
     */
    public Value forward(List<Value> x) {
        if (x.size() != w.size()) {
            throw new IllegalArgumentException("Input size does not match number of weights.");
        }
        // act = sum(w[i] * x[i]) + b
        Value act = this.b;
        for (int i = 0; i < x.size(); i++) {
            act = act.add(w.get(i).mul(x.get(i)));
        }
        return nonlin ? act.relu() : act;
    }

    @Override
    public List<Value> parameters() {
        final List<Value> params = new ArrayList<>(w);
        params.add(b);
        return params;
    }

    @Override
    public String toString() {
        return (nonlin ? "ReLU" : "Linear") + "Neuron(" + w.size() + ")";
    }

}
