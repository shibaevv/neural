package tensorflow;

import java.io.IOException;

import org.junit.jupiter.api.Test;

import lombok.extern.log4j.Log4j2;

@Log4j2
class TensorFlowTest {

    @Test
    void linearRegression() throws IOException {
        log.info("Using default arguments: {}\n{}", LinearRegressionArguments.DEFAULT_ARGS, LinearRegressionArguments.ARGS_COMMENT);
        final var mArgs = LinearRegressionArguments.builder().build();
        new LinearRegression().run(mArgs);
    }

}
