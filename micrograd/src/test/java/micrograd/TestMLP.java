package micrograd;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;

import lombok.extern.log4j.Log4j2;

@Log4j2
class TestMLP {

    @Test
    void test() throws IOException {
        // Create N training examples with 2 features each.
        // Label: 1.0 if (x1 + x2 > 1.0), otherwise -1.0.
        final int N = 100;  // number of examples
        final List<List<Value>> X = new ArrayList<>();
        final List<Double> Y = new ArrayList<>();
        final Random rand = new Random(42); // fixed seed for reproducibility

        for (int i = 0; i < N; i++) {
            final double x1 = rand.nextDouble(); // in [0, 1)
            final double x2 = rand.nextDouble();
            final double target = (x1 + x2 > 1.0) ? 1.0 : -1.0;
            // Each input is represented as a list of Value objects.
            X.add(Arrays.asList(Value.of(x1), Value.of(x2)));
            Y.add(target);
        }

        // MLP with 2 input neurons, one hidden layer with 4 neurons,
        // and an output layer with 1 neuron.
        // Here, the hidden layer neurons use ReLU (by default), and the output layer remains linear.
        // We will apply tanh on the output manually.
        final MLP mlp = new MLP(2, new int[] {4, 1});
        double learningRate = 0.1;
        int epochs = 100;

        // Training
        for (int epoch = 0; epoch < epochs; epoch++) {
            // Zero gradients from previous iteration.
            mlp.zeroGrad();

            // Initialize total loss.
            Value totalLoss = Value.of(0.0);

            // Process each training example.
            for (int i = 0; i < N; i++) {
                List<Value> x = X.get(i);
                double target = Y.get(i);
                // Forward pass
                List<Value> out = mlp.forward(x);
                // Apply tanh activation at the output.
                Value pred = out.get(0).tanh();
                // Compute mean squared error (MSE) loss
                Value diff = pred.sub(target);
                Value loss = diff.pow(2);
                totalLoss = totalLoss.add(loss);
            }
            totalLoss = totalLoss.div(N);

            // Backward pass
            totalLoss.backward();

            // Gradient descent update
            for (Value p : mlp.parameters()) {
                p.setData(p.getData() - learningRate * p.getGrad());
            }

            // Print training loss every 10 epochs.
            if (epoch % 10 == 0) {
                log.info("Epoch " + epoch + " Loss: " + totalLoss.getData());
            }
        }

        log.info("\nFinal predictions on training data:");
        for (int i = 0; i < N; i++) {
            List<Value> x = X.get(i);
            List<Value> out = mlp.forward(x);
            Value pred = out.get(0).tanh();
            int prediction = (pred.getData() > 0) ? 1 : -1;
            log.info("Input: (" + x.get(0).getData() + ", " + x.get(1).getData() + ") " +
                " Prediction: " + prediction + " (tanh output: " + pred.getData() + ")");
        }
    }

}
