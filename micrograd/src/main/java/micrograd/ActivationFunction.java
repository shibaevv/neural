package micrograd;

import java.util.Arrays;
import java.util.HashSet;

/**
 * https://www.geeksforgeeks.org/deep-learning/relu-activation-function-in-deep-learning/
 */
@FunctionalInterface
interface ActivationFunction {

    Value apply(Value data);

    /** ReLU activation function */
    @CustomName("ReLU")
    static Value relu(Value data) {
        final var d = data.getData();
        final var output = Value.builder()
                .data(d > 0 ? d : 0.0)
                .prev(new HashSet<>(Arrays.asList(data)))
                .op("ReLU")
                //.label("?")
                .build();
        output.setBackward(() -> data.addGrad((d > 0 ? 1.0 : 0.0) * output.getGrad()));
        return output;
    }

    /** Leaky ReLU activation function */
    @CustomName("LeakyReLU")
    static Value reluLeaky(Value data) {
        final double alfa = 0.01;
        final var d = data.getData();
        final var output = Value.builder()
                .data(d > 0 ? d : alfa * d)
                .prev(new HashSet<>(Arrays.asList(data)))
                .op("LeakyReLU")
                //.label("?")
                .build();
        output.setBackward(() -> data.addGrad((d > 0 ? 1.0 : 0.0) * output.getGrad()));
        return output;
    }

    /** Exponential Linear Unit (ELU) */
    @CustomName("ELU")
    static Value elu(Value data) {
        final double alfa = 1.0;
        final var d = data.getData();
        final var output = Value.builder()
                .data(d >= 0 ? d : alfa * (Math.exp(d) - 1))
                .prev(new HashSet<>(Arrays.asList(data)))
                .op("ELU")
                //.label("?")
                .build();
        output.setBackward(() -> data.addGrad((d >= 0 ? 1.0 : 0.0) * output.getGrad()));
        return output;
    }

}
