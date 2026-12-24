package tensorflow;

import java.io.IOException;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import lombok.extern.log4j.Log4j2;

@Log4j2
class TensorFlowTest {

    private Arguments mArgs;

    @BeforeEach
    void init() {
        log.warn("Using default arguments: {}\n{}", Arguments.DEFAULT_ARGS, Arguments.ARGS_COMMENT);
        mArgs = Arguments.builder().build();
    }

    @Test
    void linearRegression() throws IOException {
        new LinearRegression().run(mArgs);
   }

}
