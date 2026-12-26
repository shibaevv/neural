package tensorflow;

import java.io.IOException;

import org.junit.jupiter.api.Test;

import lombok.extern.log4j.Log4j2;
import tensorflow.cnn.CnnArguments;
import tensorflow.cnn.FasterRcnnInception;
import tensorflow.regression.LinearRegression;
import tensorflow.regression.LinearRegressionArguments;

@Log4j2
class TensorFlowTest {

    @Test
    void linearRegression() throws IOException {
        log.info("Using default arguments: {}\n{}", LinearRegressionArguments.DEFAULT_ARGS, LinearRegressionArguments.ARGS_COMMENT);
        final var mArgs = LinearRegressionArguments.builder().build();
        new LinearRegression().run(mArgs);
    }

    //@Test
    void fasterRcnnInception() throws IOException {
        log.info("Using default arguments: {}\n{}", CnnArguments.DEFAULT_ARGS, CnnArguments.ARGS_COMMENT);
        final var mArgs = CnnArguments.builder().build();
        new FasterRcnnInception().run(mArgs);
    }

}
