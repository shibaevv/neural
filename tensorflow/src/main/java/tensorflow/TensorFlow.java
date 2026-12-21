package tensorflow;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.tensorflow.Graph;
import org.tensorflow.Session;
import org.tensorflow.framework.optimizers.GradientDescent;
import org.tensorflow.framework.optimizers.Optimizer;
import org.tensorflow.ndarray.Shape;
import org.tensorflow.ndarray.StdArrays;
import org.tensorflow.op.Op;
import org.tensorflow.op.Ops;
import org.tensorflow.op.core.Placeholder;
import org.tensorflow.op.core.Variable;
import org.tensorflow.op.math.Add;
import org.tensorflow.op.math.Div;
import org.tensorflow.op.math.Mul;
import org.tensorflow.op.math.Pow;
import org.tensorflow.types.TFloat64;

import lombok.AccessLevel;
import lombok.Getter;
import lombok.RequiredArgsConstructor;
import lombok.extern.log4j.Log4j2;

@Log4j2
public class TensorFlow {

    //public static final float LEARNING_RATE = 0.1f;
    public static final String WEIGHT_VARIABLE_NAME = "weight";
    public static final String BIAS_VARIABLE_NAME = "bias";

    @Getter(value = AccessLevel.PACKAGE)
    @RequiredArgsConstructor
    private static class TrainingData {
        private final List<TFloat64> inputs; // xValues
        private final List<TFloat64> targets; // yValues

        TrainingData(int n) {
            this(new ArrayList<>(n), new ArrayList<>(n));
        }
    }

    public void run(Arguments args) throws IOException {
        final var nin = args.getNin();
        final var n = args.getN();
        final var learningRate = args.getLearningRate();

        final var trainingData = initTraining(nin, n);
        final var xValues = trainingData.getInputs().toArray(new TFloat64[0]);
        final var yValues = trainingData.getTargets();

        try (Graph graph = new Graph()) {
            Ops tf = Ops.create(graph);

            // Define placeholders
            Placeholder<TFloat64> xData = tf.placeholder(TFloat64.class, Placeholder.shape(Shape.scalar()));
            Placeholder<TFloat64> yData = tf.placeholder(TFloat64.class, Placeholder.shape(Shape.scalar()));

            // Define variables
            Variable<TFloat64> weight = tf.withName(WEIGHT_VARIABLE_NAME).variable(tf.constant(1d));
            Variable<TFloat64> bias = tf.withName(BIAS_VARIABLE_NAME).variable(tf.constant(1d));

            // Define the model function: weight*x+bias
            Mul<TFloat64> mul = tf.math.mul(xData, weight);
            Add<TFloat64> yPredicted = tf.math.add(mul, bias);

            // Define loss function MSE
            Pow<TFloat64> sum = tf.math.pow(tf.math.sub(yPredicted, yData), tf.constant(2d));
            Div<TFloat64> mse = tf.math.div(sum, tf.constant(2d * n));

            // Back-propagate gradients to variables for training
            Optimizer optimizer = new GradientDescent(graph, learningRate);
            Op minimize = optimizer.minimize(mse);

            try (Session session = new Session(graph)) {
                
            }
        }
    }

    private TrainingData initTraining(int nin, int n) throws IOException {
        // Create n training examples with 'nin' features each
        final TrainingData trainingData = new TrainingData(n);
        final var inputs = trainingData.getInputs();
        final var targets = trainingData.getTargets();
        // fixed seed for reproducibility
        final Random rand = new Random(1337); // 1337
        for (int i = 0; i < n; i++) {
            final double[] values = rand.doubles(nin).toArray();
            try (TFloat64 input = TFloat64.tensorOf(StdArrays.ndCopyOf(values))) {
                // 10 * xValues[i] + 2 + 0.1 * (rnd.nextDouble() - 0.5)
                final double target = input.streamOfDoubles().boxed()
                        .mapToDouble(Double::doubleValue).sum() > 0.5 * nin ? 1.0 : -1.0;
                inputs.add(input);
                targets.add(TFloat64.scalarOf(target));
            }
        }
        return trainingData;
    }

}
