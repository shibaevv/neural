package micrograd;

import java.util.ArrayList;
import java.util.List;

/** A layer consisting of multiple neurons. */
public class Layer implements Module {

    private final List<Neuron> neurons;

    /**
     * Constructs a layer.
     * @param nin Number of input features.
     * @param nout Number of neurons (outputs) in this layer.
     * @param nonlin Whether each neuron should apply a nonlinearity.
     */
    public Layer(int nin, int nout, boolean nonlin) {
        this.neurons = new ArrayList<>();
        for (int i = 0; i < nout; i++) {
            this.neurons.add(new Neuron(nin, nonlin));
        }
    }

    /**
     * Applies the layer to the input.
     * @param x List of input Values.
     * @return A list of output Values produced by each neuron.
     */
    public List<Value> forward(List<Value> x) {
        final List<Value> outs = new ArrayList<>();
        for (Neuron n : neurons) {
            outs.add(n.forward(x));
        }
        return outs;
    }

    @Override
    public List<Value> parameters() {
        final List<Value> params = new ArrayList<>();
        for (Neuron n : neurons) {
            params.addAll(n.parameters());
        }
        return params;
    }

    @Override
    public String toString() {
        final StringBuilder sb = new StringBuilder();
        sb.append("Layer of [");
        for (int i = 0; i < neurons.size(); i++) {
            sb.append(neurons.get(i).toString());
            if (i < neurons.size() - 1) {
                sb.append(", ");
            }
        }
        sb.append("]");
        return sb.toString();
    }

}
