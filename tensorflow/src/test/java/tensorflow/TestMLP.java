package tensorflow;

import java.io.IOException;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import lombok.extern.log4j.Log4j2;

@Log4j2
class TestMLP {

    private Arguments mArgs;

    @BeforeEach
    void init() {
        log.warn("Using default arguments:\n\t{}", Arguments.DEFAULT_ARGS);
        mArgs = Arguments.builder().build();
    }

    @Test
    void test() throws IOException {
        new TensorFlow().run(mArgs);
   }

}
