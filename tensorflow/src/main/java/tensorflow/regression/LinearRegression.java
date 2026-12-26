package tensorflow.regression;

import java.io.IOException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.stream.Collectors;

import org.tensorflow.Graph;
import org.tensorflow.Operand;
import org.tensorflow.Session;
import org.tensorflow.framework.optimizers.GradientDescent;
import org.tensorflow.ndarray.Shape;
import org.tensorflow.ndarray.StdArrays;
import org.tensorflow.op.Op;
import org.tensorflow.op.Ops;
import org.tensorflow.op.core.Placeholder;
import org.tensorflow.op.core.Variable;
import org.tensorflow.op.math.Add;
import org.tensorflow.op.math.Div;
import org.tensorflow.op.math.Pow;
import org.tensorflow.op.math.Sub;
import org.tensorflow.types.TFloat64;

import lombok.AccessLevel;
import lombok.Getter;
import lombok.RequiredArgsConstructor;
import lombok.extern.log4j.Log4j2;

/**
 * In this example LinearRegression finds the weight and bias of the linear regression during N epoch,
 * training on observations one by one.
 * <p>
 * Also, the weight and bias are extracted and printed.
 */
@Log4j2
public class LinearRegression {

    public static final String WEIGHT_VARIABLE_NAME = "weight";
    public static final String BIAS_VARIABLE_NAME = "bias";

    @Getter(value = AccessLevel.PACKAGE)
    @RequiredArgsConstructor
    private static class TrainingData {
        private final int nin;
        private final List<List<Double>> samples; // xValues
        private final List<Double> targets; // yValues

        TrainingData(int nin, int n) {
            this(nin, new ArrayList<>(n), new ArrayList<>(n));
        }
    }

    public void run(LinearRegressionArguments args) throws IOException {
        final var trainingData = initTraining(args.getNin(), args.getN());
        training(trainingData, args.getEpochs(), args.getLearningRate(),
                args.getStorePath(), args.getModelName());
    }

    // Create n training examples with 'nin' features each
    private TrainingData initTraining(int nin, int n) throws IOException {
        // Label: 1.0 if (x1 + x2 > 1.0), otherwise -1.0.
        final TrainingData trainingData = new TrainingData(nin, n);
        final List<List<Double>> samples = trainingData.getSamples();
        final List<Double> targets = trainingData.getTargets();
        // fixed seed for reproducibility
        final Random rand = new Random(1337); // 1337
        for (int i = 0; i < n; i++) {
            final List<Double> values = rand.doubles(nin).boxed()
                    .collect(Collectors.toList());
            samples.add(values);
            final double target = values.stream()
                    .mapToDouble(Double::doubleValue).sum() > 0.5 * nin ? 1.0 : -1.0;
            targets.add(target);
            log.info("Training data: values={}, target={}", values, target);
        }
        return trainingData;
    }

    private void training(TrainingData trainingData, int epochs, float learningRate,
            String storePath, String modelName) throws IOException {
        final var samples = trainingData.getSamples(); // xValues
        final var targets = trainingData.getTargets();
        final var nin = trainingData.getNin(); // samples.get(0).size();
        final var n = samples.size();

        final var modelPath = Path.of(storePath, "models", modelName);
        final var variablesPrefix = "variables";
        final var variablesPath = Path.of(modelPath.toString(), variablesPrefix);
        if (Files.notExists(variablesPath)) {
            Files.createDirectories(variablesPath);
        }
        final var prefix = Path.of(variablesPath.toString(), variablesPrefix).toString();
        try (final Graph graph = new Graph()) {
            final Ops tf = Ops.create(graph);
            //tf.withDevice(DeviceSpec.newBuilder().deviceType(DeviceType.CPU).build());

            // Define placeholders
            final Placeholder<TFloat64> xData = tf.placeholder(TFloat64.class, Placeholder.shape(Shape.of(nin)));
            final Placeholder<TFloat64> yData = tf.placeholder(TFloat64.class, Placeholder.shape(Shape.scalar()));

            // Define variables
            final Variable<TFloat64> weight = tf.withName(WEIGHT_VARIABLE_NAME).variable(tf.constant(1.0d));
            final Variable<TFloat64> bias = tf.withName(BIAS_VARIABLE_NAME).variable(tf.constant(1.0d));

            // Define the model function: 'x * weight + bias'
            final Add<TFloat64> yPredicted = tf.math.add(tf.math.mul(xData, weight), bias);

            // Define loss function MSE (mean squared error)
            final Sub<TFloat64> diff = tf.math.sub(yPredicted, yData);
            final Pow<TFloat64> loss = tf.math.pow(diff, tf.constant(2d));
            final Div<TFloat64> mse = tf.math.div(loss, tf.constant(2d * n));

            // Back-propagate gradients to variables for training
            final Op minimize = new GradientDescent(graph, learningRate).minimize(mse);

            final var yValues = targets.toArray(new Double[0]);

            try (final Session session = new Session(graph)) {
                try (DirectoryStream<Path> stream = Files.newDirectoryStream(variablesPath, variablesPrefix + ".*")) {
                    if (stream.iterator().hasNext()) {
                        session.restore(prefix);
                        log.info("Restored the variables of the session's graph: {}", prefix);
                    }
                }
                for (int step = 0; step < epochs; step++) {
                    // Train the model on data
                    for (List<Double> sample : samples) {
                        final var xValues = sample.toArray(new Double[0]);
                        for (int i = 0; i < xValues.length; i++) {
                            final Double[] x = xValues;
                            final Double target = yValues[i];
                            log.debug("Step {}: Training phase: values={}, target={}",
                                    step, x, target);
                            try (final TFloat64 xTensor = TFloat64.tensorOf(StdArrays.ndCopyOf(x));
                                 final TFloat64 yTensor = TFloat64.scalarOf(target)) {
                                session.runner()
                                        .addTarget(minimize)
                                        .feed(xData.asOutput(), xTensor)
                                        .feed(yData.asOutput(), yTensor)
                                        .run();
                            }
                        }
                    }

                    // Extract linear regression model weight and bias values
                    if (step % 10 == 0) {
                        try (final var result = session.runner()
                                .fetch(WEIGHT_VARIABLE_NAME)
                                .fetch(BIAS_VARIABLE_NAME)
                                .run()) {
                            log.info("Step {}: {}={}, {}={}",
                                    step,
                                    WEIGHT_VARIABLE_NAME, result.get(WEIGHT_VARIABLE_NAME),
                                    BIAS_VARIABLE_NAME, result.get(BIAS_VARIABLE_NAME));
                        }
                    }

                    // Let's predict y for x = 1.0
                    final double prediction = 1.0; // x
                    final double predictedY = prediction(session, xData, yData, prediction, yPredicted);
                    log.info("Step {}: Prediction: {}, Predicted: {}",
                            step, prediction, predictedY);
                }

                session.save(prefix);
                log.info("Saved the variables of the session's graph: {}", prefix);
            }
        }
    }

    private double prediction(Session session,
            Placeholder<TFloat64> xData,
            Placeholder<TFloat64> yData,
            double prediction,
            Operand<TFloat64> yPredicted) {
        final double predictedY = 0.0;
        try (final TFloat64 xTensor = TFloat64.scalarOf(prediction);
             final TFloat64 yTensor = TFloat64.scalarOf(predictedY);
             final TFloat64 yPredictedTensor = (TFloat64) session.runner()
                     .feed(xData.asOutput(), xTensor)
                     .feed(yData.asOutput(), yTensor)
                     .fetch(yPredicted)
                     .run()
                     .get(0)) {
            return yPredictedTensor.getDouble();
        }
    }

    public static void main(String[] args) throws IOException {
        log.info("Application started!");
        final var builder = LinearRegressionArguments.builder();
        if (args.length > 0) {
            log.info("Arguments received: " + String.join(", ", args));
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
                        builder.learningRate(Float.valueOf(value));
                        break;
                    case "storePath":
                        builder.storePath(value);
                        break;
                    case "modelName":
                        builder.modelName(value);
                        break;
                    default:
                        break;
                    }
                }
            }
        } else {
            log.warn("Using default arguments: {}\n{}", LinearRegressionArguments.DEFAULT_ARGS, LinearRegressionArguments.ARGS_COMMENT);
        }
        new LinearRegression().run(builder.build());
        log.info("Application completed!");
    }

}
