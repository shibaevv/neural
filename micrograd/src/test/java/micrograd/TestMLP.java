package micrograd;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;

import lombok.extern.log4j.Log4j2;

@Log4j2
class TestMLP {

    @Test
    void test() throws IOException {
        // Create n training examples with 2 features each.
        final int nin = 2;
        // Label: 1.0 if (x1 + x2 > 1.0), otherwise -1.0.
        final List<List<Value>> xData = new ArrayList<>();
        final List<Double> yData = new ArrayList<>();
        // fixed seed for reproducibility
        final int count =
                + 16 * (nin + 1) // Hidden Layer 1: 16 neurons * (2 weights + 1 bias) = 48 parameters
                + 16 * (16 + 1)  // Hidden Layer 2: 16 neurons * (16 outputs of L1 + 1 bias) = 272 parameters
                + 17 + 1;        // Output Layer:   16 weights + 1 bias = 17 parameters
        log.info("parameters={}", count); // 338
        final Random rand = new Random(1337); // 1337
        final int n = 100;  // number of examples
        for (int i = 0; i < n; i++) {
            // in [0, 1)
            final List<Double> values = Stream.generate(rand::nextDouble)
                    .limit(nin)
                    .collect(Collectors.toList());
            final double target = values.stream()
                    .mapToDouble(Double::doubleValue).sum() > 0.5 * nin ? 1.0 : -1.0;
            // Each input is represented as a list of Value objects.
            xData.add(values.stream()
                    .map(Value::of)
                    .collect(Collectors.toList()));
            yData.add(target);
        }

        // MLP with 2 input neurons,
        //   2 hidden layers neural network with 16 neurons,
        //   and an output layer with 1 neuron.
        // Here, the hidden layer neurons use ReLU (by default),
        //   and the output layer remains linear.
        // We will apply tanh on the output manually.
        final MLP mlp = new MLP(nin, new int[] {16, 16, 1});
        log.info("{}", mlp);
        final double learningRate = 0.1;
        final int epochs = 100;
        // Training
        for (int epoch = 0; epoch < epochs; epoch++) {
            // Zero gradients from previous iteration.
            mlp.zeroGrad();

            // Initialize total loss
            Value totalLoss = Value.of(0.0);
            // Process each training example.
            for (int i = 0; i < n; i++) {
                final List<Value> x = xData.get(i);
                final double target = yData.get(i);
                // Forward pass
                final List<Value> out = mlp.forward(x);
                // Apply tanh activation at the output.
                final Value pred = out.get(0).tanh();
                // Compute mean squared error (MSE) loss
                final Value diff = pred.sub(target);
                final Value loss = diff.pow(2);
                totalLoss = totalLoss.add(loss);
            }
            totalLoss = totalLoss.div(n);

            // Backward pass
            totalLoss.backward();

            // Gradient descent update
            for (Value p : mlp.parameters()) {
                p.addData(-1.0 * learningRate * p.getGrad());
            }

            // Print training loss every 10 epochs
            if (epoch % 10 == 0) {
                log.info("Step {} Loss: {}, accuracy: {}",
                    epoch, totalLoss.getData(), "?");
            }
        }

        log.info("\nFinal predictions on training data:");
        for (int i = 0; i < n; i++) {
            final List<Value> x = xData.get(i);
            final List<Value> out = mlp.forward(x);
            final Value pred = out.get(0).tanh();
            final int prediction = pred.getData() > 0 ? 1 : -1;
            log.info("Input: {} Prediction: {} (tanh output: {})",
                x, prediction, pred.getData());
        }
    }

}
