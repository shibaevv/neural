package micrograd;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;

/** Multi-Layer Perceptron. */
public class MLP implements Module {

    private final List<Layer> layers = new ArrayList<>();

    /**
     * Constructs an MLP.
     * @param nin Number of input neurons/features.
     * @param nouts Array representing the number of neurons in each layer.
     * <br/>
     * For example, new int[] {16, 16, 1} creates a 3-layer network:
     *   2 hidden layers neural network with 16 neurons,
     *   and an output layer with 1 neuron.
     * <br/>
     * Here, the hidden layer neurons use ReLU (by default),
     *   and the output layer remains linear.
     */
    public MLP(int nin, int[] nouts) {
        int szPrev = nin;
        for (int i = 0; i < nouts.length; i++) {
            // Use nonlinearity for all but the last layer.
            final boolean nonlin = i != nouts.length - 1;
            this.layers.add(new Layer(szPrev, nouts[i], nonlin));
            szPrev = nouts[i];
        }
    }

    /**
     * Applies the MLP to the input.
     * @param inputs List of input Values.
     * @return The output of the network as a list of Values.
     */
    public List<Value> forward(List<Value> inputs) {
        List<Value> out = inputs;
        for (Layer layer : layers) {
            out = layer.forward(out);
        }
        return out;
    }

    @Override
    public List<Value> parameters() {
        final List<Value> params = new ArrayList<>();
        for (Layer layer : layers) {
            params.addAll(layer.parameters());
        }
        return params;
    }

    @Override
    public String toString() {
        return String.format("MLP of [%1$s]", layers.stream()
                .map(Object::toString)
                .collect(Collectors.joining(", ")));
    }

}
