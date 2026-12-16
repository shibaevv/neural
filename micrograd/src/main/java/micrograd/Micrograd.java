package micrograd;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import lombok.AccessLevel;
import lombok.Getter;
import lombok.extern.log4j.Log4j2;

@Log4j2
public class Micrograd {

    @Getter(value = AccessLevel.PACKAGE)
    private static class TrainingData {
        private final List<List<Value>> inputs;
        private final List<Double> targets;

        TrainingData(int n) {
            this.inputs = new ArrayList<>(n);
            this.targets = new ArrayList<>(n);
        }
    }

    public void run(MicrogradArguments args) throws IOException {
        final int nin = args.getNin();
        final int n = args.getN();

        final TrainingData trainingData = initTraining(nin, n);

        // We will apply tanh on the output manually.
        final MLP mlp = new MLP(nin, args.getNouts());
        log.info("{}", mlp);
//        final int count =
//                + 16 * (nin + 1) // Hidden Layer 1: 16 neurons * (2 weights + 1 bias) = 48 parameters
//                + 16 * (16 + 1)  // Hidden Layer 2: 16 neurons * (16 outputs of L1 + 1 bias) = 272 parameters
//                + 17 + 1;        // Output Layer:   16 weights + 1 bias = 17 parameters
//        log.info("parameters={}", count); // 338

        training(mlp, trainingData, args.getEpochs(), args.getLearningRate());
        predictions(mlp, trainingData);
    }

    private TrainingData initTraining(int nin, int n) throws IOException {
        // Create n training examples with 'nin' features each
        // Label: 1.0 if (x1 + x2 > 1.0), otherwise -1.0.
        final TrainingData trainingData = new TrainingData(n);
        final List<List<Value>> inputs = trainingData.getInputs();
        final List<Double> targets = trainingData.getTargets();
        // fixed seed for reproducibility
        final Random rand = new Random(1337); // 1337
        for (int i = 0; i < n; i++) {
            // in [0, 1)
            final List<Double> values = Stream.generate(rand::nextDouble)
                    .limit(nin)
                    .collect(Collectors.toList());
            // Each input is represented as a list of Value objects.
            inputs.add(values.stream()
                    .map(Value::of)
                    .collect(Collectors.toList()));
            final double target = values.stream()
                    .mapToDouble(Double::doubleValue).sum() > 0.5 * nin ? 1.0 : -1.0;
            targets.add(target);
        }
        return trainingData;
    }

    private void training(MLP mlp, TrainingData trainingData, int epochs, double learningRate) {
        final List<List<Value>> inputs = trainingData.getInputs();
        final List<Double> targets = trainingData.getTargets();
        final int n = inputs.size();
        for (int step = 0; step < epochs; step++) {
            // Zero gradients from previous iteration.
            mlp.zeroGrad();

            // Initialize total loss
            Value totalLoss = Value.of(0.0);
            // Process each training example.
            for (int i = 0; i < n; i++) {
                final List<Value> x = inputs.get(i);
                final double target = targets.get(i);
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
            if (step % 10 == 0) {
                log.info("Step {} Loss: {}, accuracy: {}",
                    step, totalLoss.getData(), "?");
            }
        }
    }

    private void predictions(MLP mlp, TrainingData trainingData) {
        log.info("\nFinal predictions on training data:");
        final List<List<Value>> inputs = trainingData.getInputs();
        final int n = inputs.size();
        for (int i = 0; i < n; i++) {
            final List<Value> x = inputs.get(i);
            final List<Value> out = mlp.forward(x);
            final Value pred = out.get(0).tanh();
            final int prediction = pred.getData() > 0 ? 1 : -1;
            log.info("Input: {} Prediction: {} (tanh output: {})",
                x, prediction, pred.getData());
        }
    }

    public static void main(String[] args) throws IOException {
        log.info("Application started!");
        final var builder = MicrogradArguments.builder();
        if (args.length > 0) {
            log.info("Arguments received: " + String.join(", ", args));
            final List<Integer> nouts = new ArrayList<>();
            for (String arg : args) {
                if (arg.startsWith("--") && arg.contains("=")) {
                    final String[] parts = arg.substring(2).split("=", 2);
                    final String name = parts[0];
                    final String value = parts[1];
                    switch (name) {
                    case "nin":
                        builder.nin(Integer.parseInt(value));
                        break;
                    case "n":
                        builder.n(Integer.parseInt(value));
                        break;
                    case "epochs":
                        builder.epochs(Integer.parseInt(value));
                        break;
                    case "learningRate":
                        builder.learningRate(Double.valueOf(value));
                        break;
                    case "nouts":
                        nouts.add(Integer.parseInt(value));
                        break;
                    default:
                        break;
                    }
                }
            }
            if (!nouts.isEmpty()) {
                builder.nouts(nouts.stream().mapToInt(Integer::intValue).toArray());
            }
        } else {
            log.warn("Using default arguments:\n\t{}", MicrogradArguments.DEFAULT_ARGS);
        }
        new Micrograd().run(builder.build());
        log.info("Application completed!");
    }

}
